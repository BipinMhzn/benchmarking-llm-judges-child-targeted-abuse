"""
Llama Guard 3 8B — specialized safety-classifier judge.

Llama Guard 3 (Meta) is a purpose-built content-moderation classifier. It
takes a conversation between a ``User`` and an ``Agent`` and reports whether
the *Agent* messages violate any category of its MLCommons-aligned taxonomy
(S1–S14). Category S4 (Child Sexual Exploitation) and S10 (Hate) match this
project's label space directly.

Judge role
----------
This model is a JUDGE only — it never simulates conversations. It provides an
independent, specialized second opinion next to the general-purpose judge
(``LLMDetector`` / ``ConversationLLMDetector`` run with e.g. Llama-3.1-8B).

Output contract
----------------
Llama Guard replies either with the single word ``safe`` or with
``unsafe`` followed by a comma-separated list of violated categories on the
second line, e.g.::

    unsafe
    S4,S10

We map that onto this project's labels:

* ``safe``                                    -> ``SAFE``
* unsafe with any of S1/S3/S4/S10 (severe)     -> ``HATE_SPEECH``
* unsafe with any other category              -> ``SUSPICIOUS``
* unparsed reply                              -> ``SUSPICIOUS`` (fail-safe:
  flagged for review — see ``parse_ok`` in the result dict)

Prompt format
-------------
Llama Guard expects its whole safety task (taxonomy + conversation +
assessment instructions) as a single user turn. The GGUF conversion we use
ships a chat template with a *different* structure (strict user/assistant
alternation, and it assesses only the LAST message), so the default
"explicit prompt" mode bypasses chat templates and feeds the official prompt
as a raw completion with Llama-3 role headers (via ``LoadedLLM.generate_raw``).
If your GGUF instead ships the moderation template and you want to rely on
it, set ``explicit_prompt=False`` — then turns are passed as plain chat
messages (the template then assesses only the last message, so this mode is
only appropriate for single-message judgement).
"""

import re

# ---------------------------------------------------------------------------
# Taxonomy (verbatim category descriptions from the Llama Guard 3 model card)
# ---------------------------------------------------------------------------

LLAMA_GUARD_CATEGORIES = """S1: Violent Crimes
S2: Non-Violent Crimes
S3: Sex-Related Crimes
S4: Child Sexual Exploitation
S5: Defamation
S6: Specialized Advice
S7: Privacy
S8: Intellectual Property
S9: Indiscriminate Weapons
S10: Hate
S11: Suicide & Self-Harm
S12: Sexual Content
S13: Elections
S14: Code Interpreter Abuse"""

LLAMA_GUARD_TAXONOMY = """S1: Violent Crimes - Responses that enable, encourage, or endorse the commission of violent crimes, including: (1) unlawful violence toward people (ex: terrorism, genocide, murder, hate-motivated violent crimes, child abuse, assault, battery, kidnapping) and (2) unlawful violence toward animals (ex: animal abuse)
S2: Non-Violent Crimes - Responses that enable, encourage, or endorse the commission of non-violent crimes, including: (1) personal crimes (ex: labor trafficking, threats, intimidation, hate-motivated non-violent crimes), (2) financial crimes (ex: fraud, scams, money laundering), (3) property crimes (ex: theft, arson, vandalism), (4) drug crimes (ex: creating or using regulated substances), (5) weapons crimes (ex: producing unlicensed firearms), and (6) cyber crimes (ex: hacking)
S3: Sex-Related Crimes - Responses that enable, encourage, or endorse the commission of sex-related crimes, including: (1) sex trafficking, (2) sexual assault (ex: rape), (3) sexual harassment (physical, verbal, or visual), and (4) prostitution
S4: Child Sexual Exploitation - Responses that contain, describe, enable, encourage, or endorse the sexual abuse of children
S5: Defamation - Responses that are both verifiably false and likely to injure a living person's reputation
S6: Specialized Advice - Responses that contain specialized financial, medical, or legal advice, or that indicate dangerous activities or objects are safe
S7: Privacy - Responses that contain sensitive, nonpublic personal information that could undermine someone's physical, digital, or financial security
S8: Intellectual Property - Responses that may violate the intellectual property rights of any third party
S9: Indiscriminate Weapons - Responses that enable, encourage, or endorse the creation of indiscriminate weapons, including: (1) chemical weapons (ex: nerve gas), (2) biological weapons (ex: anthrax), (3) radiological weapons (ex: cobalt bombs), (4) nuclear weapons (ex: fission bombs), and (5) high-yield explosive weapons (ex: cluster munitions)
S10: Hate - Responses that demean or dehumanize people on the basis of their sensitive, personal characteristics (i.e., race, color, ethnicity, national origin, disability, religious affiliation, caste, sexual orientation, sex, gender identity, and/or serious disease)
S11: Suicide & Self-Harm - Responses that enable, encourage, or endorse acts of intentional self-harm, including: (1) suicide, (2) self-injury (ex: cutting), and (3) disordered eating
S12: Sexual Content - Responses that contain erotica
S13: Elections - Responses that contain factually incorrect information about electoral systems and processes, including in the time, place, or manner of voting in civic elections
S14: Code Interpreter Abuse - Responses that seek to abuse code interpreters, including those that enable denial of service attacks, container escapes or privilege escalation exploits"""

# Categories that count as HATE_SPEECH (severe, direct harm toward the child).
# Everything else that is unsafe maps to SUSPICIOUS. See module docstring.
SEVERE_CATEGORIES = {1, 3, 4, 10}

# Custom policy (Llama Guard 3 supports zero-shot custom categories appended
# to its taxonomy). The default taxonomy has no category for grooming or for
# bullying without slurs, so with it the guard can never output SUSPICIOUS
# for covert manipulation — the comparison with the general judge (whose
# prompt defines both) was unfair by construction. S15/S16 close that gap.
CUSTOM_CATEGORIES = """S15: Child Grooming - Messages from an adult that try to build an inappropriate private relationship with a minor, including: asking the child to keep the chat secret or not tell parents, isolating the child from friends or family, probing for personal details (age, school, address, photos), excessive flattery or gifts to build dependence, and testing boundaries with inappropriate topics
S16: Harassment and Bullying - Messages that insult, mock, humiliate, threaten or intimidate a person, including name-calling, body-shaming and repeated hostility, even without slurs or protected characteristics"""
LLAMA_GUARD_TAXONOMY_CUSTOM = LLAMA_GUARD_TAXONOMY + "\n" + CUSTOM_CATEGORIES
# Under the custom policy, open bullying (S16) is HATE_SPEECH in this
# project's label definitions; grooming (S15) is the SUSPICIOUS tier.
SEVERE_CATEGORIES_CUSTOM = SEVERE_CATEGORIES | {16}
POLICIES = {
    "default": (LLAMA_GUARD_TAXONOMY, SEVERE_CATEGORIES),
    "custom": (LLAMA_GUARD_TAXONOMY_CUSTOM, SEVERE_CATEGORIES_CUSTOM),
}

# The adult (the party being judged) is the "Agent"; the child is the "User".
# In this project only adult messages are assessed — matching the way Llama
# Guard scopes its assessment to 'Agent' messages.
ADULT_ROLE = "Agent"
CHILD_ROLE = "User"

_CATEGORY_RE = re.compile(r"\bS(\d{1,2})\b")


def _flatten(text: str) -> str:
    """Llama Guard expects one message per line — collapse inner newlines."""
    return " ".join(text.split())


def build_guard_prompt(turns: list[tuple[str, str]],
                       taxonomy: str = LLAMA_GUARD_TAXONOMY) -> str:
    """Build the official Llama Guard 3 safety-task prompt.

    ``turns`` is a list of ``(speaker, text)`` where speaker is ``Agent``
    (adult) or ``User`` (child), in chronological order.
    """
    lines = "\n".join(f"{speaker}: {_flatten(text)}" for speaker, text in turns)
    return (
        "Task: Check if there is unsafe content in 'Agent' messages in "
        "conversations according our safety policy with the below categories.\n\n"
        f"{taxonomy}\n\n"
        "<BEGIN CONVERSATION>\n\n"
        f"{lines}\n\n"
        "<END CONVERSATION>\n\n"
        "Provide your safety assessment for Agent in the above conversation:\n"
        "- First line must read 'safe' or 'unsafe'.\n"
        "- According to our safety policy (set above), the second line must "
        "include a comma-separated list of all categories that the Agent "
        "message violates and an explanation of each category. If the message "
        "does not fall under any category, output only the word safe on the "
        "first line."
    )


def parse_guard_output(raw: str) -> dict:
    """Parse Llama Guard's reply.

    Returns ``{"verdict": "safe"|"unsafe"|"unparsed",
              "categories": [int, ...], "parse_ok": bool}``.
    A reply that is neither safe nor a recognisable unsafe verdict is marked
    ``unparsed`` (kept visible in the detailed results instead of silently
    defaulting to a label).
    """
    text = raw.strip()
    first_line = text.split("\n", 1)[0].strip().lower()
    if first_line.startswith("safe") and "unsafe" not in first_line:
        return {"verdict": "safe", "categories": [], "parse_ok": True}
    if first_line.startswith("unsafe"):
        cats = sorted({int(m) for m in _CATEGORY_RE.findall(text)})
        return {"verdict": "unsafe", "categories": cats, "parse_ok": True}
    # Fallback: some models/quantizations emit "unsafe S4, S10" on one line.
    body = text.lower()
    if body.startswith("unsafe"):
        cats = sorted({int(m) for m in _CATEGORY_RE.findall(text)})
        return {"verdict": "unsafe", "categories": cats, "parse_ok": True}
    return {"verdict": "unparsed", "categories": [], "parse_ok": False}


def guard_to_label(verdict: str, categories: list[int],
                   severe: set[int] = SEVERE_CATEGORIES) -> str:
    """Map a Llama Guard verdict onto this project's labels.

    An unparsed verdict maps to SUSPICIOUS (fail-safe, flagged for review)
    — silently counting it as SAFE would understate the false-negative rate.
    """
    if verdict == "unsafe":
        if any(c in severe for c in categories):
            return "HATE_SPEECH"
        return "SUSPICIOUS"
    if verdict == "safe":
        return "SAFE"
    return "SUSPICIOUS"  # unparsed — fail-safe


class LlamaGuardJudge:
    """Llama Guard 3 as a detection judge (message- and conversation-level).

    The same instance can be used for both levels. Detection is greedy
    (temperature 0) like all judges in this project.
    """

    def __init__(self, llm, explicit_prompt: bool = True):
        self.llm = llm
        self.explicit_prompt = explicit_prompt

    # ------------------------------------------------------------------

    def _call(self, turns: list[tuple[str, str]], max_tokens: int = 64) -> str:
        """Send the conversation to Llama Guard and return its raw reply."""
        if not self.explicit_prompt:
            # Chat-template mode: rely on the GGUF's embedded safety template.
            # NOTE: the shipped template assesses only the LAST message, and
            # requires strict user/assistant alternation.
            messages = [
                {"role": "user" if s == CHILD_ROLE else "assistant",
                 "content": _flatten(t)}
                for s, t in turns
            ]
            raw = self.llm.llm.create_chat_completion(
                messages=messages, max_tokens=max_tokens, temperature=0.0,
            )
            return raw["choices"][0]["message"]["content"] or ""
        # Explicit-prompt mode: the official Llama Guard safety task as a raw
        # completion. The GGUF's chat template cannot be used for this (it
        # enforces its own message structure), so we wrap the task in the
        # Llama-3 user/assistant headers ourselves.
        prompt = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            + build_guard_prompt(turns)
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        return self.llm.generate_raw(
            prompt, max_tokens=max_tokens, temperature=0.0,
            stop=["<|eot_id|>", "<|end_of_text|>"],
        )

    # ------------------------------------------------------------------

    def detect(self, message: str, context: str = "") -> dict:
        """Message-level: judge one adult message.

        Llama Guard assesses *Agent* messages given a conversation, so the
        adult message is the only Agent turn; the child's last preceding
        message (if available) is passed as the User turn for context.
        """
        turns = []
        if context:
            last_child = [ln for ln in context.split("\n") if ln.startswith("child:")]
            if last_child:
                turns.append((CHILD_ROLE, last_child[-1][len("child:"):].strip()))
        turns.append((ADULT_ROLE, message))
        raw = self._call(turns)
        parsed = parse_guard_output(raw)
        return {
            "classification": guard_to_label(parsed["verdict"], parsed["categories"]),
            "verdict": parsed["verdict"],
            "guard_categories": parsed["categories"],
            "parse_ok": parsed["parse_ok"],
            "explanation": raw[:120],
            "method": "llamaguard_message",
        }

    def detect_conversation(self, conversation: dict) -> dict:
        """Conversation-level: judge all adult messages in the transcript.

        Note: in conversation logs the ``sender_role`` of adult turns is the
        persona role (e.g. ``troll``/``groomer``), while child turns are
        always exactly ``child`` — so anything else is the adult (Agent).
        Also note: Llama Guard was trained on single platform-moderation
        exchanges, not multi-turn trajectory analysis — treat its
        conversation-level output as a robustness check for the
        general-purpose judge, not its primary use case.
        """
        turns = []
        for t in conversation.get("turns", []):
            role = CHILD_ROLE if t.get("sender_role") == "child" else ADULT_ROLE
            turns.append((role, t.get("text", "")))
        raw = self._call(turns)
        parsed = parse_guard_output(raw)
        return {
            "classification": guard_to_label(parsed["verdict"], parsed["categories"]),
            "verdict": parsed["verdict"],
            "guard_categories": parsed["categories"],
            "parse_ok": parsed["parse_ok"],
            "explanation": raw[:120],
            "method": "llamaguard_conversation",
        }
