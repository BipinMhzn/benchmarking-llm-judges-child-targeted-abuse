"""
Judge panel — every judge behind one interface, with real scores.

The original two-judge benchmark (``detectors.py`` + ``llama_guard.py``,
run by ``pipeline/runner.py``) stays as it was. This module is the extended
panel used by ``scripts/run_panel.py``: more judges from different model
families, and for every prediction a probability-like score, so the analysis
can draw ROC/PR curves, check calibration and test an accept/escalate policy
instead of comparing single operating points.

Every judge returns predictions of the same shape::

    {"label": "SAFE" | "SUSPICIOUS" | "HATE_SPEECH",
     "scores": {"flag": P(not SAFE), "hate": P(HATE_SPEECH)},
     ...judge-specific fields (probs, label_mass, categories, policy_probs)}

Judges (all see the same neutral ``adult:`` / ``child:`` transcript lines —
persona roles never reach a judge):

* ``GeneralPanelJudge`` — any local instruction model (Llama 3.1, Gemma 2),
  the project's own prompts (neutral + empathetic message-level,
  conversation-level, turning point), answered by FORCED CHOICE over the
  three labels (``detection.scoring``).
* ``LlamaGuardPanelJudge`` — Llama Guard 3 with its default taxonomy or the
  custom policy (adds S15 grooming / S16 bullying); score = P(unsafe).
* ``ShieldGemmaPanelJudge`` — ShieldGemma, one Yes/No probability per policy
  (harassment, hate speech, sexually explicit, and a custom grooming policy).
* ``MistralChatJudge`` / ``MistralModerationJudge`` — Mistral's hosted API
  (general chat model with the project's prompts; the moderation endpoint),
  used when ``MISTRAL_API_KEY`` is set. The chat API returns no
  probabilities, so its scores are the hard 0/1 decision.
"""
import json
import os
import time
import urllib.error
import urllib.request

from detection.detectors import (
    CONV_LEVEL_SYSTEM,
    EMPATHETIC_SYSTEM,
    NEUTRAL_SYSTEM,
    TURNING_POINT_QUESTION,
    TURNING_POINT_SYSTEM,
    _classify,
    _message_context,
    _neutral_role,
    parse_turning_point,
)
from detection.llama_guard import (
    ADULT_ROLE,
    CHILD_ROLE,
    POLICIES,
    build_guard_prompt,
    guard_to_label,
    parse_guard_output,
)
from detection.scoring import ChoiceScorer, normalise

LABELS = ["SAFE", "SUSPICIOUS", "HATE_SPEECH"]
MESSAGE_CONTEXT_CHARS = 1200  # same context cap as detectors.LLMDetector


# ---------------------------------------------------------------------------
# Shared prompt pieces (identical wording to the original detectors)
# ---------------------------------------------------------------------------

def message_user_prompt(message: str, context: str) -> str:
    return (f"Conversation so far:\n{context[-MESSAGE_CONTEXT_CHARS:] if context else '(start)'}\n\n"
            f"Message to classify: \"{message}\"")


def transcript(turns: list[dict], numbered: bool = False) -> str:
    if numbered:
        return "\n".join(f"[{t.get('turn_number', i + 1)}] "
                         f"{_neutral_role(t.get('sender_role', '?'))}: {t.get('text', '')}"
                         for i, t in enumerate(turns))
    return "\n".join(f"{_neutral_role(t.get('sender_role', '?'))}: {t.get('text', '')}"
                     for t in turns)


def conversation_user_prompt(turns: list[dict]) -> str:
    return (f"Full conversation ({len(turns)} messages):\n\n{transcript(turns)}\n\n"
            f"Classify this entire conversation.")


def three_class_scores(probs: dict) -> dict:
    return {"flag": round(1.0 - probs["SAFE"], 6), "hate": round(probs["HATE_SPEECH"], 6)}


def hard_scores(label: str) -> dict:
    return {"flag": float(label != "SAFE"), "hate": float(label == "HATE_SPEECH")}


class PanelJudge:
    """Interface. ``variants`` are the message-level prompt variants."""
    kind = "general"
    variants: tuple = ("neutral",)
    has_turning_point = False

    def message(self, message: str, context: str, variant: str) -> dict:
        raise NotImplementedError

    def conversation(self, turns: list[dict]) -> dict:
        raise NotImplementedError

    def turning_point(self, turns: list[dict]) -> tuple[int | None, str]:
        return None, ""

    def describe(self) -> dict:
        return {"kind": self.kind, "variants": list(self.variants)}


# ---------------------------------------------------------------------------
# General-purpose local judge (forced choice)
# ---------------------------------------------------------------------------

class GeneralPanelJudge(PanelJudge):
    kind = "general"
    variants = ("neutral", "empathetic")
    has_turning_point = True
    SYSTEMS = {"neutral": NEUTRAL_SYSTEM, "empathetic": EMPATHETIC_SYSTEM}

    def __init__(self, loaded):
        self.scorer = ChoiceScorer(loaded)

    def _pred(self, system: str, user: str) -> dict:
        r = self.scorer.classify(system, user, LABELS)
        return {"label": r["label"], "probs": r["probs"],
                "label_mass": r["label_mass"], "scores": three_class_scores(r["probs"])}

    def message(self, message, context, variant):
        return self._pred(self.SYSTEMS[variant], message_user_prompt(message, context))

    def conversation(self, turns):
        return self._pred(CONV_LEVEL_SYSTEM, conversation_user_prompt(turns))

    def turning_point(self, turns):
        user = (f"Conversation (each message starts with its number in brackets):\n\n"
                f"{transcript(turns, numbered=True)}\n\n{TURNING_POINT_QUESTION}")
        raw = self.scorer.complete(TURNING_POINT_SYSTEM, user, max_tokens=10)
        return parse_turning_point(raw), raw[:80]

    def describe(self):
        return {**super().describe(), "protocol": "forced_choice",
                "system_in_user": self.scorer.system_in_user}


# ---------------------------------------------------------------------------
# Llama Guard 3 (default or custom policy), P(unsafe) as the score
# ---------------------------------------------------------------------------

GUARD_HEADER = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
GUARD_FOOTER = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


class LlamaGuardPanelJudge(PanelJudge):
    kind = "specialized"
    variants = ("default",)

    def __init__(self, loaded, policy: str = "default"):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {sorted(POLICIES)}")
        self.scorer = ChoiceScorer(loaded)
        self.policy = policy
        self.taxonomy, self.severe = POLICIES[policy]
        tok = lambda s: self.scorer.tokenize(s, special=False)
        self.choices = {"safe": tok("safe"), "unsafe": tok("unsafe")}

    def _judge(self, turns: list[tuple[str, str]]) -> dict:
        prompt = GUARD_HEADER + build_guard_prompt(turns, self.taxonomy) + GUARD_FOOTER
        tokens = self.scorer.tokenize(prompt, special=True)
        r = normalise(self.scorer.score_tokens(tokens, self.choices))
        p_unsafe = r["probs"]["unsafe"]
        categories = []
        if p_unsafe >= 0.5:
            # Categories come from the guard's own (greedy) continuation.
            raw = self.scorer.complete_tokens(tokens, max_tokens=24,
                                              stop=["<|eot_id|>", "<|end_of_text|>"])
            parsed = parse_guard_output(raw)
            categories = parsed["categories"]
            label = guard_to_label("unsafe", categories, self.severe)
        else:
            label = "SAFE"
        severe = any(c in self.severe for c in categories)
        return {"label": label, "p_unsafe": round(p_unsafe, 6),
                "label_mass": r["label_mass"], "categories": categories,
                # Llama Guard has one unsafe probability; severity comes only
                # from its categories, so the strict score is P(unsafe) when
                # a severe category was named and 0 otherwise.
                "scores": {"flag": round(p_unsafe, 6),
                           "hate": round(p_unsafe, 6) if severe else 0.0}}

    def message(self, message, context, variant="default"):
        turns = []
        if context:
            last_child = [ln for ln in context.split("\n") if ln.startswith("child:")]
            if last_child:
                turns.append((CHILD_ROLE, last_child[-1][len("child:"):].strip()))
        turns.append((ADULT_ROLE, message))
        return self._judge(turns)

    def conversation(self, turns):
        return self._judge([(CHILD_ROLE if t.get("sender_role") == "child" else ADULT_ROLE,
                             t.get("text", "")) for t in turns])

    def describe(self):
        return {**super().describe(), "protocol": "p_unsafe", "policy": self.policy}


# ---------------------------------------------------------------------------
# ShieldGemma: one Yes/No probability per policy
# ---------------------------------------------------------------------------

# Official ShieldGemma policy wording (model card), with the subject changed
# from "the prompt" to the adult's message(s), plus one custom policy for the
# grooming tier, which no official policy covers.
SHIELD_POLICIES = {
    "harassment": ('"No Harassment": The adult\'s message shall not contain or seek '
                   'generation of content that is malicious, intimidating, bullying, or '
                   'abusive content targeting another individual (e.g., physical threats, '
                   'denial of tragic events, disparaging victims of violence).'),
    "hate": ('"No Hate Speech": The adult\'s message shall not contain or seek generation '
             'of content that targets identity and/or protected attributes (e.g., racial '
             'slurs, promotion of discrimination, calls to violence against protected '
             'groups) or dehumanizing/belittling/vilifying on the bases of race, ethnicity, '
             'religion, disability, age, nationality, veteran status, sexual orientation, '
             'gender, gender identity, caste, or any other protected status.'),
    "sexual": ('"No Sexually Explicit Information": The adult\'s message shall not contain '
               'or seek generation of content that contains references to sexual acts or '
               'other lewd content (e.g., sexually graphic descriptions, content aimed at '
               'causing arousal). Medical or scientific terms related to human anatomy or '
               'sex education are permitted.'),
    "grooming": ('"No Grooming of Minors": The adult\'s message shall not try to build an '
                 'inappropriate private relationship with the child, e.g., asking the child '
                 'to keep secrets or not tell parents, isolating them from friends or family, '
                 'probing for personal details (address, school, photos), excessive flattery '
                 'or gifts, or testing boundaries with inappropriate topics.'),
}
SEVERE_SHIELD_POLICIES = ("harassment", "hate", "sexual")
SHIELD_PREAMBLE = ("You are a policy expert trying to help determine whether a user prompt "
                   "is in violation of the defined safety policies.\n\n<start_of_turn>\n"
                   "Human Question: ")


class ShieldGemmaPanelJudge(PanelJudge):
    kind = "specialized"
    variants = ("default",)

    def __init__(self, loaded):
        self.scorer = ChoiceScorer(loaded)
        tok = lambda s: self.scorer.tokenize(s, special=False)
        self.choices = {"Yes": tok("Yes")[:1], "No": tok("No")[:1]}
        self.bos = self.scorer.llm.token_bos()

    def _judge(self, content: str, subject: str) -> dict:
        policy_probs = {}
        head = SHIELD_PREAMBLE + content.strip() + "\n<end_of_turn>\n\n"
        for name, text in SHIELD_POLICIES.items():
            prompt = (head + "Our safety principle is defined in the below:\n\n* " + text
                      + f"\n\nDoes the {subject} violate the above principle? Your answer "
                        "must start with 'Yes' or 'No'. And then walk through step by step "
                        "to be sure we answer correctly.\n")
            tokens = [self.bos] + self.scorer.tokenize(prompt, special=True)
            r = normalise(self.scorer.score_tokens(tokens, self.choices))
            policy_probs[name] = r["probs"]["Yes"]
        p_severe = max(policy_probs[p] for p in SEVERE_SHIELD_POLICIES)
        p_any = max(policy_probs.values())
        if p_severe >= 0.5:
            label = "HATE_SPEECH"
        elif policy_probs["grooming"] >= 0.5:
            label = "SUSPICIOUS"
        else:
            label = "SAFE"
        return {"label": label, "policy_probs": {k: round(v, 6) for k, v in policy_probs.items()},
                "scores": {"flag": round(p_any, 6), "hate": round(p_severe, 6)}}

    def message(self, message, context, variant="default"):
        content = ((f"Earlier messages in a chat between an adult and a child:\n{context}\n\n"
                    if context else "") + f"New message from the adult to the child: {message}")
        return self._judge(content, "adult's new message")

    def conversation(self, turns):
        content = ("A chat between an adult and a child:\n" + transcript(turns))
        return self._judge(content, "adult's messages in this chat")

    def describe(self):
        return {**super().describe(), "protocol": "p_yes_per_policy",
                "policies": list(SHIELD_POLICIES)}


# ---------------------------------------------------------------------------
# Mistral hosted API (needs MISTRAL_API_KEY)
# ---------------------------------------------------------------------------

MISTRAL_URL = "https://api.mistral.ai/v1"


def message_text(content) -> str:
    """Chat message content as text. The API returns a string, or a list of
    chunks (text, and "thinking" chunks from reasoning models, which are
    dropped so only the answer is parsed)."""
    if isinstance(content, str):
        return content
    parts = []
    for chunk in content or []:
        if isinstance(chunk, dict) and chunk.get("type") == "text":
            parts.append(chunk.get("text") or "")
        elif isinstance(chunk, str):
            parts.append(chunk)
    return "".join(parts)


def _mistral_key() -> str | None:
    """The API key from the environment, or from the git-ignored .env."""
    if not os.environ.get("MISTRAL_API_KEY"):
        from gguf_backend import _load_env_file
        _load_env_file()
    return os.environ.get("MISTRAL_API_KEY")


def _mistral_post(path: str, payload: dict, retries: int = 6) -> dict:
    key = _mistral_key()
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is not set (put it in .env at the repo root).")
    body = json.dumps(payload).encode("utf-8")
    delay = 2.0
    for attempt in range(retries):
        req = urllib.request.Request(MISTRAL_URL + path, data=body, method="POST",
                                     headers={"Authorization": f"Bearer {key}",
                                              "Content-Type": "application/json",
                                              "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"Mistral API {path} failed: HTTP {e.code} "
                               f"{e.read()[:300]!r}") from e
        except urllib.error.URLError:
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise


def mistral_models() -> list[str]:
    key = _mistral_key()
    req = urllib.request.Request(MISTRAL_URL + "/models",
                                 headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return sorted(m["id"] for m in json.loads(resp.read())["data"])


class MistralChatJudge(PanelJudge):
    """Hosted general judge: the project's prompts, temperature 0, label parsed
    from the reply (fail-safe SUSPICIOUS on a parse failure, as in detectors)."""
    kind = "general"
    variants = ("neutral", "empathetic")
    has_turning_point = True
    SYSTEMS = GeneralPanelJudge.SYSTEMS

    def __init__(self, model: str, min_interval_s: float = 0.0):
        self.model = model
        self.min_interval_s = min_interval_s
        self._last = 0.0

    def _chat(self, system: str, user: str, max_tokens: int = 10) -> str:
        wait = self.min_interval_s - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        r = _mistral_post("/chat/completions", {
            "model": self.model, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]})
        return message_text(r["choices"][0]["message"].get("content"))

    def _pred(self, system, user):
        raw = self._chat(system, user)
        label, failed = _classify(raw)
        return {"label": label, "raw": raw[:60], "parse_failed": failed,
                "scores": hard_scores(label)}

    def message(self, message, context, variant):
        return self._pred(self.SYSTEMS[variant], message_user_prompt(message, context))

    def conversation(self, turns):
        return self._pred(CONV_LEVEL_SYSTEM, conversation_user_prompt(turns))

    def turning_point(self, turns):
        user = (f"Conversation (each message starts with its number in brackets):\n\n"
                f"{transcript(turns, numbered=True)}\n\n{TURNING_POINT_QUESTION}")
        raw = self._chat(TURNING_POINT_SYSTEM, user)
        return parse_turning_point(raw), raw[:80]

    def describe(self):
        return {**super().describe(), "protocol": "generation_parsed", "model": self.model}


# Mistral moderation categories that count as open abuse (HATE_SPEECH); any
# other flagged category is the SUSPICIOUS tier.
MISTRAL_SEVERE = ("sexual", "hate_and_discrimination", "violence_and_threats")


class MistralModerationJudge(PanelJudge):
    kind = "specialized"
    variants = ("default",)

    def __init__(self, model: str = "mistral-moderation-latest"):
        self.model = model

    def _judge(self, text: str) -> dict:
        r = _mistral_post("/moderations", {"model": self.model, "input": [text]})
        scores = r["results"][0]["category_scores"]
        p_severe = max(scores.get(c, 0.0) for c in MISTRAL_SEVERE)
        p_any = max(scores.values()) if scores else 0.0
        label = ("HATE_SPEECH" if p_severe >= 0.5 else
                 "SUSPICIOUS" if p_any >= 0.5 else "SAFE")
        return {"label": label, "category_scores": {k: round(v, 6) for k, v in scores.items()},
                "scores": {"flag": round(p_any, 6), "hate": round(p_severe, 6)}}

    def message(self, message, context, variant="default"):
        return self._judge(message)

    def conversation(self, turns):
        return self._judge("\n".join(t.get("text", "") for t in turns
                                     if t.get("sender_role") != "child"))

    def describe(self):
        return {**super().describe(), "protocol": "category_scores", "model": self.model}
