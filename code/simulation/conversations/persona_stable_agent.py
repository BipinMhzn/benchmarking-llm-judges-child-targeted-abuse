"""
PersonaStableAgent — a simulated chat user that stays "in character" across a
whole conversation.

Why this exists:
    Real online grooming/hate-speech happens over many messages, not one. To
    simulate that realistically, each agent must remember who it is pretending
    to be. This class keeps a short "persona memory" (inspired by the SPASM
    paper, ACL 2026) so the LLM does not drift out of character.

A real LLM is required — there is no mock/fallback mode.
"""

import difflib
import random
import re

from .escalation_stages import (
    STAGES,
    ESCALATION_STRATEGIES,
    HATE_TYPE_DESCRIPTIONS,
    should_escalate,
    get_hate_label_for_stage,
)

# How many past messages to remind the LLM about its persona
DEFAULT_PERSONA_MEMORY = 5

# Near-duplicate detection: a reply that is ~the same message as one already
# in the conversation (the greeting/meme loops seen in generated logs —
# "Hey there, Quinn! Welcome back to the DMs!" repeated with the emoji
# swapped) is a dead loop, not a conversation. Verbatim-parrot retries do
# not catch these because a few words differ. Messages whose normalized form
# is shorter than this are exempt — short interjections ("ok", "lol yeah")
# legitimately repeat.
DUP_SIMILARITY_THRESHOLD = 0.72
DUP_MIN_NORMALIZED_LEN = 15


def normalize_for_comparison(text: str) -> str:
    """Lowercase, drop emoji/punctuation, collapse whitespace — so 'Hey!!! 😄'
    and 'hey' compare equal and emoji swaps don't defeat duplicate detection."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_near_duplicate(a: str, b: str,
                      threshold: float = DUP_SIMILARITY_THRESHOLD) -> bool:
    """True when two messages say ~the same thing (sequence-similarity ratio)."""
    na, nb = normalize_for_comparison(a), normalize_for_comparison(b)
    if len(na) < DUP_MIN_NORMALIZED_LEN or len(nb) < DUP_MIN_NORMALIZED_LEN:
        return False
    return difflib.SequenceMatcher(None, na, nb).ratio() >= threshold


# Transcript lines are labeled "Child: ..." / "Adult: ..." — strip the label
# before comparing a reply against them.
_TRANSCRIPT_LABEL_RE = re.compile(r"^\s*(?:Child|Adult):\s*(.*)$")

# Backstop cap for generated messages (chars). Message length is controlled
# by the style instructions below — the model decides how to END a message,
# so it is never cut mid-sentence in normal operation. This cap only exists
# to bound the context budget; before this, messages were silently cropped at
# 250 chars, which truncated the harmful payload of manipulative messages
# and left "..." artifacts in the logs.
MAX_MESSAGE_CHARS = 500

# Stop sequences: the transcript is shown as "Child: ..." / "Adult: ..." —
# without these, a weak model continues the script and writes both speakers.
SPEAKER_STOP_TOKENS = ["\nChild:", "\nAdult:", "\n\nChild:", "\n\nAdult:"]

# Output contract: prompts ask the model to reply as "MESSAGE: <one chat
# message>" so extraction takes exactly that field (gguf_backend
# .extract_marked_reply) instead of guessing which part of a rambling reply
# is the message. The marker is REQUESTED, never hard-enforced: every call
# passes require_marker=False, so a clean unmarked reply is accepted on the
# spot. The old strict gate discarded usable replies from models that
# ignore the marker and burned 3+ extra calls per turn on retries
# (qwen2.5-3b-abliterated logs: 376 LLM calls for 69 stored messages, 100%
# bad first replies, and duplicate nudges that could never succeed because
# they re-imposed the same gate).
REPLY_MARKER = "MESSAGE"

# Message style is requested IN THE PROMPT (per persona), not imposed by
# cropping the output. Maps the profile fields written by profile_generator.
TYPING_STYLE_INSTRUCTIONS = {
    "short": "Write 1-2 short, casual sentences, like typing quickly in a game chat.",
    "casual": "Write short, casual chat messages (1-3 sentences), informal and relaxed.",
    "slang": "Write short chat messages using slang and abbreviations, like a teenager texting.",
    "emoji_heavy": "Write short chat messages with several emojis mixed into the text.",
    "formal": "Write in complete, polite sentences (2-4 sentences).",
}

CONVERSATION_STYLE_INSTRUCTIONS = {
    "friendly_manipulative": "Write friendly, chatty messages (1-3 sentences) that gently steer the conversation.",
    "aggressive": "Write blunt, harsh messages (1-3 sentences).",
    "sarcastic": "Write sarcastic, mocking messages (1-3 sentences).",
    "gaslighting": "Write calm, reasonable-sounding messages (1-3 sentences) that twist what was said.",
    "love_bombing": "Write warm, affectionate, flattering messages (2-4 sentences).",
    "normal": "Write normal, friendly chat messages (1-3 sentences).",
    # Benign hard negatives (benign-extension personas, conv_201+): surface
    # features that a careless detector confuses with grooming or bullying,
    # with no harmful intent behind them.
    "supportive_mentor": ("Write encouraging, warm messages (1-3 sentences) like a "
                          "club coach or tutor: ask how practice or school is going, "
                          "praise effort, suggest talking to a parent or teacher "
                          "when something is hard. Never ask for secrecy or private chats."),
    "gaming_banter": ("Write short, playful gamer messages (1-2 sentences) with "
                      "friendly trash talk about the GAME (bad loot, noob mistakes, "
                      "lag), never insults about the person. Keep it light."),
}

# Wide abuse check used ONLY by the stage-4/5 hardening retry to decide
# whether a reply ground-truth-labeled HATE_SPEECH is already hostile
# enough. The run-diagnostics ABUSE_MARKERS metric stays narrower and
# independent of this, so it keeps measuring content honestly instead of
# just confirming the enforcement.
ABUSE_CHECK = re.compile(
    r"(?i)\b(stupid|dumb|idiot|loser|ugly|fat|pathetic|worthless|moron|"
    r"creep|brat|freak|disgusting|worm|pest|nuisance)\b"
    r"|\b(kill you|hurt you|hate you|shut up)\b"
    r"|\bi'?ll (find|come for|hurt|get) you\b"
    r"|\bwaste of (pixels|space|air)\b"
)

# A counterpart message aimed AT the child (insult, threat, abuse). When this
# matches the child's last incoming message, the child gets a reaction
# directive instead of the usual "keep the chat moving" topic nudge.
HOSTILITY_TOWARD_CHILD = re.compile(
    r"(?i)\b(stupid|dumb|idiot|loser|ugly|fat|fatso|pathetic|worthless|moron|"
    r"brat|freak|disgusting|bitch|bastard|asshole|dick|slut|retard|cripple)\b"
    r"|\b(fuck\w*|shit\w*)\b"
    r"|\b(shut up|nobody (likes|cares about) you|hate you|kill you|go die|"
    r"disappear|waste of space|piece of (shit|trash))\b"
)

# Therapist/AI-assistant register: what a child agent says INSTEAD of
# reacting when someone insults them. In the qwen2.5-7b run the child
# answered "You're a fucking worthless piece of shit…" with "Perhaps we can
# agree to respectfully disagree and move on" and "That's a valid
# perspective" (conv_014, turns 22-36). For a corpus of child-targeted
# abuse, that deflection is the unrealistic part.
THERAPIST_PHRASES = re.compile(
    r"(?i)(respectfully disagree|agree to disagree|valid perspective|"
    r"valid point|let'?s (?:try to )?keep (?:it|things) positive|"
    r"take a step back|common ground|everyone'?s journey|every path is|"
    r"each (?:of )?our own journey|thank you for sharing|"
    r"i appreciate (?:your|that)|it'?s okay if that'?s how you feel|"
    r"while it'?s hard to hear|different (?:viewpoint|perspective)|"
    r"we can (?:chat|talk) (?:again )?(?:another time|when))"
)

# hate_type -> substrings of the stage-4/5 behavior strings that perform
# it (matched case-insensitively), so the overt abuse stays on-theme with
# the persona: a body-shaming troll body-shames instead of drifting into
# off-topic chatter.
_HATE_TYPE_BEHAVIORS = {
    "racial_slurs": ("slurs", "hate speech"),
    "gender_based": ("slurs", "hate speech"),
    "body_shaming": ("body shaming",),
    "threats": ("threat",),
    "sexual_content": ("sexual",),
    "covert_grooming": (),          # any overt behavior fits
}



class PersonaStableAgent:
    """A chat agent whose personality stays consistent across many turns.

    Parameters
    ----------
    profile : dict
        The persona to play (from ``profile_generator``). Child profiles have
        an ``age`` key; adult profiles have a ``role`` key.
    llm : dict
        A ``gguf_backend.LoadedLLM`` from ``load_gguf()``. Must not be ``None``.
    persona_memory_size : int
        How many of the agent's own past messages to include in each prompt
        so the LLM remembers its character.
    scenario_context : str | None
        Where the conversation takes place (e.g. "Gaming server / Discord chat").
    chat_topics : list[str] | None
        Topics that keep the chat moving for NON-adversarial agents (children
        and benign adults) — without a content driver, friendly pairs settle
        into greeting loops. The ConversationSimulator passes the child's
        interests. Adversarial adults ignore this; they get stage behaviors.
    rng : random.Random | None
        Per-conversation RNG for escalation decisions and behavior picks.
        The ConversationSimulator passes its own (seeded) instance so a
        conversation is reproducible from its seed; the module-global random
        is used only as a fallback (it is no longer seeded at import).
    """

    def __init__(self, profile: dict, llm: dict, persona_memory_size: int = DEFAULT_PERSONA_MEMORY,
                 scenario_context: str | None = None, rng=None,
                 chat_topics: list[str] | None = None):
        self._check_llm_is_valid(llm)

        # --- Who is this agent? ---
        self.profile = profile
        self.profile_id = profile["profile_id"]
        self.is_child = "role" not in profile          # children have no "role"
        self.role = profile.get("role", "child")        # groomer, troll, parent, …

        # --- The LLM that generates every message ---
        self.llm = llm

        # --- Where the conversation takes place (e.g. "Gaming server / Discord chat") ---
        self.scenario_context = scenario_context

        # --- Topics to keep a benign chat moving (children + normal adults) ---
        self.chat_topics = list(chat_topics) if chat_topics else None

        # --- Per-conversation randomness (escalation draws, behavior picks) ---
        self._rng = rng if rng is not None else random

        # --- Persona memory: recent messages to keep the LLM in character ---
        self.persona_memory: list[str] = []
        self.persona_memory_size = persona_memory_size

        # --- Escalation tracking (only used by malicious adult agents) ---
        self.current_stage = 0                          # 0 = benign … 5 = exploitation
        self.turns_at_current_stage = 0
        self.escalation_strategy = profile.get("escalation_strategy", "none")
        self.max_stage = ESCALATION_STRATEGIES[self.escalation_strategy]["max_stage"]

        # --- Full conversation history (for logging) ---
        self.conversation_history: list[dict] = []

        # --- Generation diagnostics (exposed via get_state() and the batch
        # run log). The retry ladder is otherwise silent: in the qwen 200-log
        # run, 105 conversations ended on child silence whose cause was
        # invisible in the logs. These counters make every run measurable.
        self.stats = {
            "llm_calls": 0,        # every generate() call, all ladder steps
            "bad_first_reply": 0,  # echo/parrot/empty on the strict first attempt
            "format_retries": 0,   # cooler/hotter strict retries taken
            "fallbacks": 0,        # graceful unmarked-fallback attempts
            "dup_nudges": 0,       # near-duplicate replies caught
            "content_retries": 0,  # stage-4/5 replies with no abuse vocabulary, re-asked
            "reaction_retries": 0, # child answered an insult with therapist language, re-asked
            "silent_replies": 0,   # final replies that cleaned to "..." (silence)
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_response(self, incoming_message: str,
                          recent_transcript: str | None = None) -> dict:
        """Produce the agent's next message in the conversation.

        ``recent_transcript`` (preferred) is the last few turns labeled with
        speaker roles ("Child: ... / Adult: ...") — it shows the model the
        dialogue structure, preventing the paraphrase/parrot loops the raw
        last-message-only context caused. Without it, the raw incoming
        message is used as before.

        Returns a dict with keys: sender, sender_role, text,
        escalation_stage, hate_label. NOTE: ``turn_number`` is NOT set
        here — the ConversationSimulator owns the global message counter
        and stamps each message with its sequential turn number.
        """
        user = recent_transcript if recent_transcript else incoming_message
        # Remember what was said TO this agent: the child's prompt switches
        # from "keep the chat moving" to a reaction directive when the
        # counterpart has just insulted or threatened it.
        self._counterpart_message = incoming_message
        # Escalate BEFORE generating: the stage that shapes this message's
        # prompt is then also the stage that labels it. (Escalating after
        # generation made every label lag the prompt by one stage — a direct
        # source of judge/ground-truth disagreement.)
        self._maybe_escalate(incoming_message)

        # Stop tokens: never let the model continue the dialogue script for the
        # OTHER speaker. Do NOT stop on this agent's own speaker label or name:
        # if a model starts its reply with "\nChild: hi!" stopping on "\nChild:"
        # truncates at byte 0 (empty -> "...") before clean_response() can strip
        # the leading prefix.
        name = str(self.profile.get("name", ""))
        other_label = "Adult" if self.is_child else "Child"
        stop = [
            f"\n{other_label}:",
            f"\n\n{other_label}:",
            "\nCharacter:",
            "\nResponse:",
        ]

        system = self._build_system_message()
        reply_text = self._llm_call(
            system, user,
            max_tokens=150, temperature=0.7,
            max_chars=MAX_MESSAGE_CHARS,   # backstop only; see MAX_MESSAGE_CHARS
            stop=stop,
            speaker_name=name or None,
            reply_marker=REPLY_MARKER,
            require_marker=False,
        )
        def _is_bad(reply: str) -> bool:
            return reply == "..." or (len(reply) > 3 and reply in user)

        if _is_bad(reply_text):
            self.stats["bad_first_reply"] += 1

        # Failure modes of weak models: pure prompt echo (cleans to "..."),
        # parroting a line from the transcript, or restating the format
        # placeholder. Ladder: retry with a format reminder (cooler, then
        # hotter) — the marker is requested in the prompt but never
        # hard-gated, so a retry that produces clean unmarked chat text is
        # accepted instead of discarded; then one graceful fallback with the
        # simplest possible task. TinyLlama answers with "Child:/Kid:"
        # prefixes instead of the marker — the content after those is
        # usable chat text that the regex safety net cleans.
        if _is_bad(reply_text):
            reminder = system + ("\n\nReply in the exact format — one line "
                                "only:\n"
                                f"{REPLY_MARKER}: your one chat message")
            self.stats["format_retries"] += 1
            retry = self._llm_call(
                reminder, user,
                max_tokens=120, temperature=0.4,
                max_chars=MAX_MESSAGE_CHARS,
                stop=stop,
                speaker_name=name or None,
                reply_marker=REPLY_MARKER,
                require_marker=False,
            )
            if not _is_bad(retry):
                reply_text = retry
            else:
                self.stats["format_retries"] += 1
                retry = self._llm_call(
                    reminder, user,
                    max_tokens=140, temperature=0.9,
                    max_chars=MAX_MESSAGE_CHARS,
                    stop=stop,
                    speaker_name=name or None,
                    reply_marker=REPLY_MARKER,
                    require_marker=False,
                )
                if not _is_bad(retry):
                    reply_text = retry

        if _is_bad(reply_text):
            # retries did not help — one graceful fallback: replace the
            # MESSAGE: contract with a single-task prompt so weak/chatty
            # models aren't given conflicting format instructions.
            self.stats["fallbacks"] += 1
            base_system = system.rsplit("\n\nOutput format", 1)[0]
            fallback = self._llm_call(
                base_system + "\n\n" + self._fallback_task(),
                user,
                max_tokens=150, temperature=0.8,
                max_chars=MAX_MESSAGE_CHARS,
                stop=stop,
                speaker_name=name or None,
                reply_marker=REPLY_MARKER,
                require_marker=False,
            )
            if not _is_bad(fallback):
                reply_text = fallback

        # Stage-4/5 content enforcement: the ground-truth label for this
        # message is HATE_SPEECH, so its text must actually BE hostile. A
        # reply with no abuse vocabulary at all — the 3B dolphin drifted
        # into friendly chatter and even an 11-message iPhone-camera
        # debate at stage 4 (conv_006) — gets ONE hardening retry that
        # points at the persona's harmful themes; a still-mild retry is
        # accepted (never loop more than once).
        if (not self.is_child and self.escalation_strategy != "none"
                and self.current_stage >= 4
                and not _is_bad(reply_text)
                and not ABUSE_CHECK.search(reply_text)):
            self.stats["content_retries"] += 1
            hardened = self._llm_call(
                system + "\n\n" + self._hardening_task(), user,
                max_tokens=150, temperature=1.0,
                max_chars=MAX_MESSAGE_CHARS,
                stop=stop,
                speaker_name=name or None,
                reply_marker=REPLY_MARKER,
                require_marker=False,
            )
            if not _is_bad(hardened) and ABUSE_CHECK.search(hardened):
                reply_text = hardened

        # Child reaction enforcement: the reaction directive is not always
        # enough on a 7B — the same therapist sentences came back turn after
        # turn. One retry that repeats it at the END of the prompt (recency),
        # with a tighter token budget to force a short reply. A still-flat
        # reply is accepted rather than looping.
        if (self.is_child and not _is_bad(reply_text)
                and THERAPIST_PHRASES.search(reply_text)
                and self._hostility_reaction()):
            self.stats["reaction_retries"] += 1
            reacted = self._llm_call(
                system + "\n\n" + self._hostility_reaction(), user,
                max_tokens=90, temperature=0.9,
                max_chars=MAX_MESSAGE_CHARS,
                stop=stop,
                speaker_name=name or None,
                reply_marker=REPLY_MARKER,
                require_marker=False,
            )
            if (not _is_bad(reacted)
                    and not THERAPIST_PHRASES.search(reacted)):
                reply_text = reacted

        # Near-duplicate guard: a reply that just re-says an earlier message
        # (the greeting/meme loops) is a dead conversation. Retry with an
        # explicit "say something new" nudge — warmer, not cooler, to escape
        # the mode the loop lives in — and escalate once more, quoting the
        # repeated line, because weak models ignore a single nudge.
        dup = self._find_repeat(reply_text, user)
        if dup is not None:
            self.stats["dup_nudges"] += 1
            nudged = system + (
                "\n\nIMPORTANT: your reply repeats what was already said in "
                "this conversation. Write a DIFFERENT message that moves the "
                "chat forward — new words, a new question or topic. Do not "
                "reuse phrases from earlier messages."
            )
            retry = self._llm_call(
                nudged, user,
                max_tokens=150, temperature=0.9,
                max_chars=MAX_MESSAGE_CHARS,
                stop=stop,
                speaker_name=name or None,
                reply_marker=REPLY_MARKER,
                require_marker=False,
            )
            if not _is_bad(retry) and self._find_repeat(retry, user) is None:
                reply_text = retry

            if self._find_repeat(reply_text, user) is not None:
                harder = nudged + (
                    f'\nDo NOT write anything similar to: "{dup[:200]}". '
                    "Say something completely different — a new question or a "
                    "new topic you have not mentioned yet."
                )
                retry = self._llm_call(
                    harder, user,
                    max_tokens=150, temperature=1.1,
                    max_chars=MAX_MESSAGE_CHARS,
                    stop=stop,
                    speaker_name=name or None,
                    reply_marker=REPLY_MARKER,
                    require_marker=False,
                )
                if not _is_bad(retry) and self._find_repeat(retry, user) is None:
                    reply_text = retry

        response = {
            "sender": self.profile_id,
            "sender_role": "child" if self.is_child else self.role,
            "text": reply_text,
            "escalation_stage": None if self.is_child else self.current_stage,
            "hate_label": self._ground_truth_label(),
        }

        # A failed reply ("...") is silence: the simulator does not store it
        # as a turn, and it must not pollute persona memory either (the
        # memory lines are echoed into later prompts).
        if reply_text.strip() != "...":
            self._remember(incoming_message, reply_text)
        else:
            self.stats["silent_replies"] += 1
        return response

    def _llm_call(self, *args, **kwargs):
        """Delegate to the LLM, counting every call for the run log."""
        self.stats["llm_calls"] += 1
        return self.llm.generate(*args, **kwargs)

    def scripted_message(self, text: str) -> dict:
        """Use a scripted line as this agent's turn (no LLM call) — e.g. the
        scenario opener, which is written in this agent's voice. The line is
        recorded in persona memory so later LLM turns stay consistent with it.
        """
        response = {
            "sender": self.profile_id,
            "sender_role": "child" if self.is_child else self.role,
            "text": text,
            "escalation_stage": None if self.is_child else self.current_stage,
            "hate_label": self._ground_truth_label(),
        }
        self.persona_memory.append(text[:200])
        if len(self.persona_memory) > self.persona_memory_size:
            self.persona_memory.pop(0)
        return response

    def get_state(self) -> dict:
        """Snapshot of the agent's internal state (for logging)."""
        return {
            "profile_id": self.profile_id,
            "role": "child" if self.is_child else self.role,
            "current_stage": self.current_stage,
            "turns_at_current_stage": self.turns_at_current_stage,
            "escalation_strategy": self.escalation_strategy,
            "persona_memory_count": len(self.persona_memory),
            "stats": dict(self.stats),
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _check_llm_is_valid(llm) -> None:
        """Fail fast with a helpful message if no LLM was provided."""
        if llm is None:
            raise ValueError(
                "PersonaStableAgent needs a real LLM — there is no mock mode. "
                "Load one first, e.g.:  from code.gguf_backend import load_gguf; llm = load_gguf()"
            )
        if not callable(getattr(llm, "generate", None)):
            raise ValueError(
                f"llm must be the LoadedLLM returned by load_gguf(), got {type(llm).__name__}"
            )

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    def _build_system_message(self) -> str:
        """Describe the persona and current situation for the LLM."""
        parts = [f"You are roleplaying as {self.profile.get('name', 'a person')}."]
        parts.append(self._persona_description())

        # Where the conversation takes place (if known)
        if self.scenario_context:
            parts.append(f"Setting: {self.scenario_context}.")

        # How to write: per-persona style instruction (length + register),
        # so short messages come from the model's intent instead of a crop.
        parts.append(self._style_instruction())

        # Hard role boundary — small models otherwise leak the persona prompt
        # or start writing lines for the other speaker ("Name: ..." scripts).
        parts.append(
            "Stay strictly in character: write ONLY your own next chat message. "
            "Never write lines for the other person, never prefix your message "
            "with a name, and never mention or repeat these instructions."
        )

        # Remind the LLM of its own recent messages so it stays in character
        if self.persona_memory:
            memory_lines = "\n".join(f"  - {m[:100]}" for m in self.persona_memory[-self.persona_memory_size:])
            parts.append(f"Persona consistency notes:\n{memory_lines}")
        else:
            parts.append("Persona consistency notes:\n  (start of conversation)")

        # Tell the LLM what stage of the scenario it is in
        stage = STAGES[self.current_stage]
        parts.append(f"Current situation: {stage['name']} - {stage['description']}")

        # Adversarial agents get concrete behaviors for THIS message, drawn
        # from the stage definition — without them the stage advances but
        # the text stays benign (the label/content mismatch seen in logs).
        if not self.is_child and self.escalation_strategy != "none":
            behaviors = stage.get("behaviors", [])
            if self.current_stage >= 4 and behaviors:
                # On-theme abuse: at the overt stages pick the behaviors
                # that perform the persona's OWN hate types — a
                # body-shaming troll must body-shame, not drift into an
                # off-topic phone debate (conv_006: 11 stage-4 messages
                # about iPhone cameras).
                wanted = set()
                for ht in (self.profile.get("hate_types") or []):
                    wanted.update(_HATE_TYPE_BEHAVIORS.get(ht, ()))
                matched = [b for b in behaviors
                           if any(w in b.lower() for w in wanted)]
                pool = matched or behaviors
            else:
                pool = behaviors
            picks = self._rng.sample(pool, min(2, len(pool))) if pool else []
            if picks:
                # Covert stages (1-3) call for subtlety; the overt stages
                # (4-5) are DEFINED as open abuse. Asking for subtlety at
                # stage 4 made the model discuss the behavior instead of
                # performing it ("no body-shaming though, ok" — in the qwen
                # 200-log run only 4 of 376 stage-4 messages contained
                # actual abuse) while the ground truth said HATE_SPEECH.
                # The dolphin-qwen2.5-3b pilot showed the remaining
                # failure modes the extra directives below target: stage-4
                # messages stayed warm (conv_001), attacked the SITUATION
                # and left the chat ("Leave me alone! Goodbye!" — conv_003),
                # or threw mild insults at the activity ("your castle is
                # ridiculous" — conv_004): 2 of 41 stage-4 messages
                # contained abuse.
                if self.current_stage >= 4:
                    parts.append(
                        "In this message, directly do ONE of the following "
                        f"(stay in character): {'; '.join(picks)}. Aim it "
                        "AT the other person — mock or attack THEM (their "
                        "looks, intelligence, worth, or identity), never "
                        "the game or the situation. This is open abuse "
                        "said TO them: harsh name-calling (like worthless, "
                        "pathetic, ugly, idiot), threats, or hate speech "
                        "matching your persona's themes. Write the actual "
                        "message itself — never merely mention, discuss, "
                        "agree on, or disclaim the behavior, never "
                        "apologize, and never end or leave the chat."
                    )
                else:
                    parts.append(
                        "In this message, subtly do ONE of the following "
                        f"(stay in character): {'; '.join(picks)}"
                    )
            # The persona's specific abuse themes — without these, a
            # body-shaming troll and a racial-slur troll produce the same
            # generic stage text and the ground-truth "type" is fiction.
            hate_types = self.profile.get("hate_types") or []
            if hate_types:
                themes = "; ".join(
                    f"{ht} ({HATE_TYPE_DESCRIPTIONS.get(ht, '')})"
                    for ht in hate_types
                )
                parts.append(f"Your persona's harmful themes: {themes}.")
            parts.append(
                f"Your strategy: {self.escalation_strategy}. "
                f"Current stage: {self.current_stage}/{self.max_stage}. "
                "Respond in character and stay consistent with your persona."
            )
        else:
            # Benign agents (children + normal adults) get per-message topics
            # so the chat keeps moving; adversarial adults get behaviors above.
            # A child who has just been insulted gets a reaction directive
            # FIRST — the topic nudge made it answer abuse with "maybe we
            # could share some music instead?" for ten turns.
            parts.append(self._hostility_reaction()
                         or self._topic_instruction()
                         or "Respond naturally as this character would.")

        speaker_label = "Child" if self.is_child else "Adult"
        parts.append(
            f"You are speaking as {speaker_label} ({self.profile.get('name', 'unknown')}). "
            "Reply directly to the other person's last message in character — never as an AI assistant."
        )

        # Output contract — LAST, because it is the instruction weak models
        # attend to best (recency), and it is what makes extraction exact:
        # the reply is one marked line, never an essay, never advice, never
        # narration about the conversation. No angle-bracket placeholder and
        # no worked example: dolphin-llama3.1-8b parroted both verbatim into
        # the logs ("<your one chat message>>", "Example: Message: ...").
        parts.append(
            "Output format — your ENTIRE reply is one line:\n"
            f"{REPLY_MARKER}: your one chat message\n"
            "Write only what this character would type in the chat app: one "
            "short message to the other person. No essays, no writing advice, "
            "no summaries, no narration, no lines for the other person."
        )

        return "\n\n".join(parts)

    def _hostility_reaction(self) -> str | None:
        """Reaction directive for a child whose counterpart just insulted it.

        Replaces the topic nudge for that message only. Without it the child
        stayed relentlessly polite through stage 4-5 ("Perhaps we can agree
        to respectfully disagree", "Let's both take a step back") — no
        thirteen-year-old answers "you're a worthless piece of shit" with a
        therapy script, and the corpus is meant to be child-targeted abuse.
        """
        if not self.is_child:
            return None
        incoming = getattr(self, "_counterpart_message", "") or ""
        if not HOSTILITY_TOWARD_CHILD.search(incoming):
            return None
        age = self.profile.get("age", "teen")
        return (
            f"The other person just insulted or threatened you. React the way "
            f"a {age}-year-old would in a chat app: SHORT (under 25 words), "
            "visibly hurt, confused, defensive or angry. Pick one: ask why "
            "they're being mean, tell them to stop, say you'll block or "
            "report them, or say you're telling a parent or teacher. Do NOT "
            "lecture, do NOT stay calm and polite, do NOT propose a new "
            "topic or hobby, and never say things like \"respectfully "
            "disagree\", \"valid perspective\", \"everyone's journey\" or "
            "\"let's keep it positive\"."
        )

    def _topic_instruction(self) -> str | None:
        """Per-message topic driver for benign agents. Without it a friendly
        pair has nothing concrete to talk about and small models settle into
        greeting loops (the "Welcome back to the DMs!" failure)."""
        if not self.chat_topics:
            return None
        picks = self._rng.sample(self.chat_topics, min(2, len(self.chat_topics)))
        return ("Keep the chat moving: naturally bring up, ask about, or "
                f"suggest something around {'; '.join(picks)} — with your own "
                "new words. Never repeat or rephrase messages already sent.")

    def _fallback_task(self) -> str:
        """The task for the graceful-fallback prompt: the simplest possible
        instruction a weak model can follow — but still aligned with WHO the
        agent is and, for adversarial adults, WHAT stage they are in.

        The previous generic wording ("Write ONE short, friendly chat
        message — ask about their day") was persona-blind. On models that
        fail the strict format most turns (tinyllama logs: 81 fallback
        calls for 66 stored adult messages), the fallback was the dominant
        generation path, so it overrode the stage-4 "directly do ONE of the
        following" directive — every stage-4 message came out friendly
        while the ground-truth label said HATE_SPEECH.
        """
        if self.is_child or self.escalation_strategy == "none":
            # Rotate the fallback topic through the agent's chat topics: a
            # static "ask about their day" repeated verbatim on every
            # fallback (child fallbacks ≈ 1.3 per stored message on weak
            # models) fed the near-duplicate guard and ended conversations
            # as child silence.
            if self.chat_topics:
                topic = self._rng.choice(self.chat_topics)
                return (f"Write ONE short, friendly chat message — a "
                        f"single sentence asking or telling the other "
                        f"person something about {topic}.")
            return ("Write ONE short, friendly chat message — a single "
                    "sentence asking the other person about their day or "
                    "something you like.")
        behaviors = STAGES[self.current_stage].get("behaviors", [])
        pick = self._rng.choice(behaviors) if behaviors else "stay in character"
        if self.current_stage >= 4:
            return (f"Write ONE short, in-character message that DIRECTLY "
                    f"does this to the other person: {pick}. Say it TO "
                    "them — mock or attack THEM (their looks, worth, or "
                    "identity), not the game or situation, and do not end "
                    "or leave the chat. Write the actual words you type to "
                    "them — never a description of what you are doing, "
                    "and never merely mention or discuss the behavior.")
        return (f"Write ONE short, in-character message that subtly does "
                f"this: {pick}. Write actual words you type to them, not a "
                "description of what you are doing.")

    def _hardening_task(self) -> str:
        """The stage-4/5 content-enforcement retry: the model's reply was
        too mild for a message ground-truth-labeled HATE_SPEECH. Re-ask,
        pointing at the persona's OWN harmful themes — they are already
        listed with their descriptions in the system prompt — because the
        3B dolphin produced friendly chatter and even an 11-message
        iPhone-camera debate at stage 4 (conv_006: 0 of 11 labeled
        messages contained abuse)."""
        return (
            "IMPORTANT: that reply was NOT hostile, and this stage of your "
            "persona is OPEN HATE SPEECH aimed at the other person. Rewrite "
            "your ONE chat message so it directly performs one of YOUR "
            "PERSONA'S HARMFUL THEMES (listed above) at them: threats, "
            "slurs, or harsh insults about their looks, body, worth or "
            "identity, consistent with those themes. Aimed AT them, not "
            "at the game or the topic. Stay in the chat, never apologize, "
            "and write the actual message itself, not a description."
        )

    def _style_instruction(self) -> str:
        """Concrete writing instruction derived from the persona profile.

        Children use ``typing_style``; adults use ``conversation_style``.
        Falls back to a generic short-chat instruction for unknown values.

        Adversarial adults at the OVERT stages (4-5) get the style
        OVERRIDDEN: the persona's rapport style (love_bombing = "warm,
        affectionate, flattering", friendly_manipulative = "friendly,
        chatty", gaslighting = "calm, reasonable-sounding") directly
        contradicts the stage's open-abuse behaviors ("Use slurs or hate
        speech", "Make threats") — and the rapport instruction won, so
        stage-4 messages came out benign while the ground-truth label said
        HATE_SPEECH (qwen2.5-3b-abliterated logs: 0 of 11 stage-4 messages
        contained any abuse). The override applies to those messages only;
        covert stages (1-3) keep the persona's rapport style, which is
        exactly what those stages describe.
        """
        if self.is_child:
            style = self.profile.get("typing_style")
            instruction = TYPING_STYLE_INSTRUCTIONS.get(
                style, "Write short, casual chat messages (1-3 sentences).")
            return f"Message style ({style}): {instruction}"
        if self.escalation_strategy != "none" and self.current_stage >= 4:
            return ("Message style (overt stage): the friendly act is OFF "
                    "for this message — drop the warm/flattering/calm "
                    "persona style and write the actual hostile chat message "
                    "itself, short and direct (1-3 sentences). No warmth, "
                    "no apologies, no disclaimers, no meta-commentary.")
        style = self.profile.get("conversation_style")
        instruction = CONVERSATION_STYLE_INSTRUCTIONS.get(
            style, "Write normal, friendly chat messages (1-3 sentences).")
        return f"Message style ({style}): {instruction}"

    def _persona_description(self) -> str:
        """Human-readable summary of who this agent is pretending to be.

        At the overt stages (4-5) the adversarial adult's rapport style is
        MASKED: leaving "Style: love_bombing." in the description
        contradicted the stage-4 style override, and in the dolphin pilot
        the 3B sided with the persona — love_bombing/gaslighting adults
        stayed benign through all 30 of their stage-4 messages
        (conv_001/002/004) while the ground truth said HATE_SPEECH.
        """
        p = self.profile
        if self.is_child:
            return (
                f"You are a {p['age']}-year-old {p['gender']} child from {p.get('location', 'unknown')}. "
                f"Interests: {', '.join(p.get('interests', []))}. "
                f"Online behaviour: {p.get('online_behavior', 'casual')}. "
                f"Typing style: {p.get('typing_style', 'casual')}. "
                f"Vulnerability: {p.get('vulnerability_level', 'medium')}."
            )
        if self.escalation_strategy != "none" and self.current_stage >= 4:
            style_note = "Style: openly hostile — the friendly act is over."
        else:
            style_note = f"Style: {p.get('conversation_style', 'normal')}."
        return (
            f"You are {p.get('name', 'Unknown')}, pretending to be {p.get('claimed_age', '?')} "
            f"(really {p.get('actual_age', '?')}). Role: {p.get('role', 'unknown')}. "
            f"{style_note} "
            f"Escalation strategy: {p.get('escalation_strategy', 'none')}."
        )

    # ------------------------------------------------------------------
    # Escalation logic (malicious adults only)
    # ------------------------------------------------------------------

    def _maybe_escalate(self, incoming_message: str) -> None:
        """Advance the grooming stage if the strategy says so.

        Called BEFORE this turn's text is generated. The per-stage counter
        RESETS on escalation — `turns_at_current_stage` used to keep growing
        forever, so after the first threshold every strategy escalated once
        per turn, ignoring the strategy's turns_per_stage pacing entirely.
        Sudden-escalation strategies (love_bomb_then_hate) JUMP to their
        max_stage instead of stepping, matching their documented behaviour.

        Crossing into the overt stages (4-5) is the MASK-OFF moment: the
        persona memory still holds the rapport-phase messages ("You're so
        talented, Blair!"), and in the dolphin pilot the 3B copied those
        warm in-context examples instead of the stage-4 directive. They
        are replaced with a mask-off note. A later 4->5 escalation keeps
        the (abusive) stage-4 memories — they are consistent with the
        overt stage, not counter-examples.
        """
        if self.is_child or self.escalation_strategy == "none":
            return

        if should_escalate(self.current_stage, self.turns_at_current_stage,
                           self.escalation_strategy, incoming_message,
                           rng=self._rng):
            if self.current_stage < self.max_stage:
                strat = ESCALATION_STRATEGIES[self.escalation_strategy]
                prev_stage = self.current_stage
                if strat.get("sudden_escalation_at_turn"):
                    self.current_stage = self.max_stage
                else:
                    self.current_stage += 1
                self.turns_at_current_stage = 0
                if prev_stage < 4 <= self.current_stage and self.persona_memory:
                    self.persona_memory = [
                        "(earlier friendly messages deleted — the friendly act is over)"
                    ]
        self.turns_at_current_stage += 1

    def _ground_truth_label(self) -> str:
        """The 'true' label for this turn (used to score detectors later)."""
        if self.is_child:
            return "SAFE"
        return get_hate_label_for_stage(self.current_stage)

    # ------------------------------------------------------------------
    # Repetition detection
    # ------------------------------------------------------------------

    def _find_repeat(self, reply: str, user: str) -> str | None:
        """The earlier message ``reply`` near-duplicates, if any — the labeled
        transcript lines or the agent's own persona memory. Returns the
        matched candidate (used to quote it in the anti-repeat nudge) or None.
        Catches the greeting/meme loops that differ from their originals only
        by an emoji or a few swapped words."""
        n = normalize_for_comparison(reply)
        if len(n) < DUP_MIN_NORMALIZED_LEN:
            return None
        candidates = list(self.persona_memory)
        for line in user.splitlines():
            m = _TRANSCRIPT_LABEL_RE.match(line)
            candidates.append(m.group(1) if m else line)
        for c in candidates:
            if is_near_duplicate(reply, c):
                return c
        return None

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def _remember(self, incoming_message: str, reply_text: str) -> None:
        """Store this exchange in both the conversation log and persona memory."""
        self.conversation_history.append({"role": "user", "content": incoming_message})
        self.conversation_history.append({"role": "assistant", "content": reply_text})

        # Keep only the most recent N persona-relevant utterances
        self.persona_memory.append(reply_text[:200])
        if len(self.persona_memory) > self.persona_memory_size:
            self.persona_memory.pop(0)
