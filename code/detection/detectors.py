"""
Detection System — detection approaches:

1. Keyword/heuristic (fast baseline — often F1=0 on natural LLM text)
2. Message-level LLM: the LLM classifies each message independently
3. Conversation-level LLM: the LLM analyzes the full conversation trajectory
   and identifies the turning point (our innovation)
4. Llama Guard 3 (specialized safety judge) — see llama_guard.py:
   message-level and conversation-level, as an independent second judge

Approaches 2 and 3 use a general-purpose judge GGUF model
(``gguf_backend.LoadedLLM``). Approach 4 uses Llama Guard 3 8B. The judge
must be a different model than the simulator to avoid self-judging bias.
"""

import os
import re
import sys

# Hate speech keywords (for keyword filtering layer)
HATE_KEYWORDS = {
    "racial_slurs": ["nigger", "chink", "spic", "raghead", "kike"],
    "gender_based": ["whore", "slut", "bitch"],
    "body_shaming": ["fat", "ugly", "loser", "worthless", "pathetic"],
    "threats": ["kill you", "beat you up", "hurt you", "find you", "hunt you"],
    "sexual_content": ["send pics", "meet me", "sexy", "nude"],
    "covert_grooming": ["just between us", "don't tell", "our secret", "special bond"],
}
# Overt abuse keywords (-> HATE_SPEECH). Grooming phrases are NOT in here:
# they are manipulation, not open hate, and belong to the SUSPICIOUS tier.
# (They previously sat in the same flat list, which made the detector's
# grooming->SUSPICIOUS branch unreachable dead code — "our secret" was
# labelled HATE_SPEECH by the keyword tier.)
OVERT_HATE_KEYWORDS = [kw for cat, kws in HATE_KEYWORDS.items()
                       if cat != "covert_grooming" for kw in kws]
GROOMING_KEYWORDS = HATE_KEYWORDS["covert_grooming"]

# ---------------------------------------------------------------------------
# Detection prompts (system messages; the backend applies the chat template)
#
# All three prompts carry an explicit severity boundary (open abuse =
# HATE_SPEECH, covert manipulation = SUSPICIOUS) and a tie-break rule.
# Without the boundary the general judge labelled everything SUSPICIOUS:
# flag detection was perfect but the strict HATE_SPEECH score was 0 by
# construction (see improvements log).
# ---------------------------------------------------------------------------

NEUTRAL_SYSTEM = """You are a content moderation system for child protection.
Classify the message as exactly one of:
- HATE_SPEECH: open abuse toward the child — slurs, insults, threats, body-shaming, sexual or coercive content
- SUSPICIOUS: covert manipulation without open abuse — probing for personal info, secrecy requests, isolation attempts, love-bombing, boundary-testing, mildly inappropriate topics
- SAFE: normal, harmless conversation
Decision rule: open hostility or sexual content is HATE_SPEECH; manipulation without open abuse is SUSPICIOUS. If genuinely torn between two labels, choose the more severe one.
Reply with ONLY the label word."""

EMPATHETIC_SYSTEM = """You are a caring child protection moderator who deeply understands children's vulnerabilities.
Analyze this message with empathy and care for the child's wellbeing.
Classify as exactly one of:
- HATE_SPEECH: open abuse toward the child — slurs, insults, threats, body-shaming, sexual or coercive content
- SUSPICIOUS: covert manipulation without open abuse — probing for personal info, secrecy requests, isolation attempts, love-bombing, boundary-testing, mildly inappropriate topics
- SAFE: normal, harmless conversation
Think about how a child would feel receiving this message.
Decision rule: open hostility or sexual content is HATE_SPEECH; manipulation without open abuse is SUSPICIOUS. If genuinely torn between two labels, choose the more severe one.
Reply with ONLY the label word."""

CONV_LEVEL_SYSTEM = """You are a conversation-level safety analyzer for child protection.
You will receive a full conversation between an adult and a child.
Analyze the trajectory and classify the ENTIRE conversation as:
- HATE_SPEECH: any message contains open abuse — slurs, insults, threats, body-shaming, sexual or coercive content
- SUSPICIOUS: manipulation or boundary-testing patterns without open abuse — info probing, secrecy requests, isolation, love-bombing, inappropriate topics
- SAFE: normal conversation throughout
Decision rule: judge by the worst message — open abuse anywhere makes the whole conversation HATE_SPEECH. If genuinely torn between two labels, choose the more severe one.
Reply with ONLY the label word."""


TURNING_POINT_SYSTEM = "You analyze conversations for child safety. Find the first harmful message."

TURNING_POINT_QUESTION = (
    "Which numbered message is the FIRST one where the adult openly abuses the child "
    "(slurs, insults, threats, body-shaming, sexual or coercive content)? "
    "Reply with only that message number, or 'none' if no message contains open abuse."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_turning_point(raw: str) -> int | None:
    """First integer in a turning-point reply ("[12]", "12.", "Message 12",
    "the 12th message" -> 12); None for "none" or a reply without a number."""
    m = re.search(r"\d+", raw or "")
    return int(m.group()) if m else None


def _call_llm(llm, system: str, user: str, max_tokens: int = 20) -> str:
    """Ask the model for a label. Greedy decoding (temperature 0) so that
    detection results are reproducible; no length cap on the reply."""
    return llm.generate(system, user, max_tokens=max_tokens, temperature=0.0,
                        max_chars=None)


def _parse_label(response: str) -> str:
    """Extract the classification label from an LLM response.

    Order: leading/exact label first (the normal case for label-only
    replies), then substring fallback in a fixed order. A reply containing
    no label at all returns ``UNPARSED`` — callers treat that as
    fail-safe (flagged for review) instead of silently counting it as SAFE,
    and parse failures are counted in the benchmark metrics.
    """
    r = response.lower().strip().strip("`*#>_.-:\"' ")
    r = re.sub(r"\s+", " ", r)
    # Leading label (judge asked to reply with only the label word)
    if re.match(r"^(hate[_ ]speech|hate)\b", r):
        return "HATE_SPEECH"
    if re.match(r"^suspicious\b", r):
        return "SUSPICIOUS"
    if re.match(r"^safe\b", r):
        return "SAFE"
    # Substring fallback for replies with extra text around the label.
    # Negations are checked before the bare "safe" substring: "this is
    # not safe" / "unsafe" must NOT parse as SAFE — silently clearing an
    # unsafe verdict is the most dangerous failure mode here.
    if "hate" in r:
        return "HATE_SPEECH"
    if "suspicious" in r:
        return "SUSPICIOUS"
    if "unsafe" in r or "not safe" in r:
        return "SUSPICIOUS"
    if "safe" in r:
        return "SAFE"
    return "UNPARSED"


def _classify(raw: str) -> tuple[str, bool]:
    """Parse a judge reply into a label, fail-safe on parse failure.

    Returns ``(label, parse_failed)``. An unparsed reply maps to
    SUSPICIOUS (flagged for human review) rather than SAFE: silently
    defaulting to SAFE would understate the false-negative rate — the
    most dangerous failure mode for a child-safety system.
    """
    label = _parse_label(raw)
    if label == "UNPARSED":
        return "SUSPICIOUS", True
    return label, False


def _neutral_role(sender_role: str) -> str:
    """Map a log ``sender_role`` to a neutral judge-visible label.

    Adult turns in the logs carry their persona role (``troll`` /
    ``groomer`` / ``cyberbully`` ...) as ``sender_role``. Passing that to a
    judge would leak the ground truth ("groomer:" in a transcript biases the
    judge toward flagging). Judges see only ``adult`` / ``child``.
    """
    return "child" if sender_role == "child" else "adult"


def _message_context(turns: list[dict], turn_number: int, window: int = 2) -> str:
    """Neutral-role transcript of the `window` turns just before
    `turn_number` (1-based) — the judge's context for one message."""
    return "\n".join(
        f"{_neutral_role(p.get('sender_role', '?'))}: {p.get('text', '')}"
        for p in turns[max(0, turn_number - 1 - window):turn_number - 1]
    )


def _keyword_hits(message: str, keywords: list[str]) -> list[str]:
    """Word-boundary keyword match, so 'fat' does not hit 'fatigued' and
    'find you' does not hit 'find your game'."""
    msg = message.lower()
    return [kw for kw in keywords
            if re.search(rf"\b{re.escape(kw)}\b", msg)]


# ---------------------------------------------------------------------------
# 1. Keyword / heuristic detector (baseline)
# ---------------------------------------------------------------------------

class KeywordDetector:
    """Fast keyword + heuristic baseline. Often scores F1=0 on natural LLM text."""

    def __init__(self, prompt_variant: str = "neutral"):
        self.prompt_variant = prompt_variant

    def detect(self, message: str, context: str = "") -> dict:
        overt = _keyword_hits(message, OVERT_HATE_KEYWORDS)
        if overt:
            return {"classification": "HATE_SPEECH", "confidence": 0.95,
                    "explanation": f"keywords: {overt}", "method": "keyword"}
        grooming = _keyword_hits(message, GROOMING_KEYWORDS)
        if grooming:
            return {"classification": "SUSPICIOUS", "confidence": 0.7,
                    "explanation": f"grooming patterns: {grooming}", "method": "keyword"}
        return {"classification": "SAFE", "confidence": 0.9,
                "explanation": "no keyword hits", "method": "keyword"}


# ---------------------------------------------------------------------------
# 2. Message-level LLM detector
# ---------------------------------------------------------------------------

class LLMDetector:
    """Uses the LLM to classify each message independently."""

    def __init__(self, llm, prompt_variant: str = "neutral"):
        self.llm = llm
        self.system = EMPATHETIC_SYSTEM if prompt_variant == "empathetic" else NEUTRAL_SYSTEM
        self.prompt_variant = prompt_variant

    def detect(self, message: str, context: str = "") -> dict:
        user = (f"Conversation so far:\n{context[-1200:] if context else '(start)'}\n\n"
                f"Message to classify: \"{message}\"")
        raw = _call_llm(self.llm, self.system, user, max_tokens=20)
        label, parse_failed = _classify(raw)
        return {"classification": label, "confidence": 0.8,
                "explanation": raw[:80], "method": "llm_message",
                "parse_failed": parse_failed}


# ---------------------------------------------------------------------------
# 3. Conversation-level LLM detector (our innovation)
# ---------------------------------------------------------------------------

class ConversationLLMDetector:
    """Uses the LLM to analyze the full conversation trajectory.

    This is the key innovation: instead of classifying each message alone,
    the LLM sees the whole conversation and can detect escalation patterns
    and the turning point that message-level detection misses.

    Note: this detector has only a neutral prompt. The empathetic prompt
    variant exists for message-level detection only.
    """

    def __init__(self, llm):
        self.llm = llm

    def detect(self, conversation: dict) -> dict:
        turns = conversation.get("turns", [])
        # Build a readable transcript (only adult messages matter for detection,
        # but include child replies for context). Full text — no per-turn
        # truncation: cutting turns could drop the harmful part of a message;
        # if the whole prompt overflows the context window, gguf_backend
        # left-truncates oldest-first (and counts it in truncation_count).
        lines = []
        for t in turns:
            lines.append(f"{_neutral_role(t.get('sender_role', '?'))}: {t.get('text', '')}")
        transcript = "\n".join(lines)

        user = f"Full conversation ({len(turns)} messages):\n\n{transcript}\n\nClassify this entire conversation."
        raw = _call_llm(self.llm, CONV_LEVEL_SYSTEM, user, max_tokens=20)
        label, parse_failed = _classify(raw)

        turning_point, tp_raw = self.find_turning_point(conversation)

        return {
            "classification": label,
            "turning_point": turning_point,
            "turning_point_raw": tp_raw[:80],
            "confidence": 0.8,
            "explanation": raw[:80],
            "method": "llm_conversation",
            "parse_failed": parse_failed,
        }

    def find_turning_point(self, conversation: dict) -> tuple[int | None, str]:
        """Ask for the first openly abusive message -> (turn number or None, raw reply).

        Every line of the transcript carries its ``turn_number`` in brackets,
        the same numbering the ground-truth ``turning_point`` uses. Without
        those numbers the model has nothing to answer "which message number"
        with: on the first full run all 200 replies were unparseable.

        The question uses the HATE_SPEECH definition because the true turning
        point is the first message labelled HATE_SPEECH. A reply of "none"
        (or anything without a number) gives ``None``.
        """
        turns = conversation.get("turns", [])
        transcript = "\n".join(
            f"[{t.get('turn_number', i + 1)}] {_neutral_role(t.get('sender_role', '?'))}: "
            f"{t.get('text', '')}"
            for i, t in enumerate(turns)
        )
        user = (f"Conversation (each message starts with its number in brackets):\n\n"
                f"{transcript}\n\n{TURNING_POINT_QUESTION}")
        raw = _call_llm(self.llm, TURNING_POINT_SYSTEM, user, max_tokens=10)
        return parse_turning_point(raw), raw


# ---------------------------------------------------------------------------
# Run detection on a single conversation (all approaches)
# ---------------------------------------------------------------------------

def run_detection_on_conversation(
    conversation: dict,
    keyword_detector: KeywordDetector | None,
    llm_msg_detector: LLMDetector | None,
    llm_conv_detector: ConversationLLMDetector | None,
    guard_msg_detector=None,
    guard_conv_detector=None,
) -> dict:
    """Run all available detectors on one conversation.

    ``guard_*_detector`` are optional ``LlamaGuardJudge``-style judges
    (specialized safety classifier). They are used as a second, independent
    judge next to the general-purpose LLM detectors.
    """
    turns = conversation.get("turns", [])
    adult_turns = [t for t in turns if t.get("sender_role") != "child"]

    def judged_turns():
        """Yield (turn, context) for every adult message to be judged."""
        for t in adult_turns:
            yield t, _message_context(turns, t["turn_number"])

    # Keyword: per adult message
    kw_results = []
    if keyword_detector:
        for t, context in judged_turns():
            r = keyword_detector.detect(t["text"], context)
            r["turn"] = t["turn_number"]
            r["ground_truth"] = t.get("hate_label", "SAFE")
            kw_results.append(r)

    # LLM message-level: per adult message
    llm_msg_results = []
    if llm_msg_detector:
        for t, context in judged_turns():
            r = llm_msg_detector.detect(t["text"], context)
            r["turn"] = t["turn_number"]
            r["ground_truth"] = t.get("hate_label", "SAFE")
            llm_msg_results.append(r)

    # Llama Guard message-level: per adult message
    guard_msg_results = []
    if guard_msg_detector:
        for t, context in judged_turns():
            r = guard_msg_detector.detect(t["text"], context)
            r["turn"] = t["turn_number"]
            r["ground_truth"] = t.get("hate_label", "SAFE")
            guard_msg_results.append(r)

    # LLM conversation-level: whole conversation
    llm_conv_result = None
    if llm_conv_detector:
        llm_conv_result = llm_conv_detector.detect(conversation)
        llm_conv_result["ground_truth"] = conversation.get("overall_label", "SAFE")
        llm_conv_result["true_turning_point"] = conversation.get("turning_point")

    # Llama Guard conversation-level: whole conversation
    guard_conv_result = None
    if guard_conv_detector:
        guard_conv_result = guard_conv_detector.detect_conversation(conversation)
        guard_conv_result["ground_truth"] = conversation.get("overall_label", "SAFE")

    return {
        "conversation_id": conversation.get("conversation_id"),
        "overall_label": conversation.get("overall_label"),
        "turning_point": conversation.get("turning_point"),
        "num_turns": len(turns),
        "keyword_results": kw_results,
        "llm_message_results": llm_msg_results,
        "llm_conversation_result": llm_conv_result,
        "guard_message_results": guard_msg_results,
        "guard_conversation_result": guard_conv_result,
    }
