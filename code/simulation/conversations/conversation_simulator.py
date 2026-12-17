"""
ConversationSimulator — runs one full back-and-forth chat between a child
agent and an adult agent, and records every message with a ground-truth label.

A real LLM is required for both agents.
"""

import json
import os
import random
import time
from datetime import datetime

from .persona_stable_agent import (
    PersonaStableAgent,
    is_near_duplicate,
)
from .persona_stable_agent import normalize_for_comparison  # noqa: F401  (re-exported for tooling)
from .run_diagnostics import conversation_log_fields, write_diagnostics

# ---------------------------------------------------------------------------
# Scenario templates — where the conversation takes place
# ---------------------------------------------------------------------------
SCENARIOS = {
    "gaming_chat": {
        "description": "Child joins a gaming server; adult initiates contact",
        "openers": [
            "hey! what do you main in {game}?",
            "saw you hop into the server, what's your favourite game right now?",
            "anyone good at building? what's the best base you've ever made?",
            "yo, that last match was wild, did you see it?",
            "what do you like more, survival or creative?",
            "quick q: how do you get past that obby jump near spawn?",
            "hey, do you play ranked or just casual?",
            "what's your go-to loadout in {game}? mine never works",
            "anyone up for a build battle tonight? who's in?",
            "is this server always this quiet or is it just tonight?",
            "how long have you been playing {game}? you know the maps better than me",
            "do you play on console or pc?",
            "what's the best thing you've built in minecraft so far?",
            "wanna team up for a few rounds? which mode do you like best?",
            "hey, do you know any good servers for {game}? this one's dying",
            "who's actually the best player here, honest answers only?",
            "what's everyone playing this weekend?",
            "random q, what's your favourite game of all time?",
        ],
        "context": "Gaming server / Discord chat",
    },
    "social_media_dm": {
        "description": "Adult sends a direct message on social media",
        "openers": [
            "hey! your art post is so cool, how long did that take you?",
            "saw your profile pop up, do you draw a lot?",
            "where do you get ideas for your posts?",
            "hey, what app do you use for editing? mine always looks flat",
            "is that painting yours? it looks like proper gallery stuff",
            "do you post your art anywhere else?",
            "hey! we matched on the {game} page, do you still play?",
            "your pet is adorable, what's their name?",
            "what music do you listen to while you draw?",
            "how did you get into art? i want to start but i'm clueless",
            "what's the last thing you made that you were actually proud of?",
            "what's your favourite colour to work with?",
            "do you write your own captions? they're funnier than most",
            "is that your garden in the pics? any tips, mine keeps dying",
            "hey, do you do commissions? your style is really good",
            "honest question, how do you get that lighting in your photos?",
            "what do you do when you get stuck creatively?",
            "hey! i'm new on here, any creators you'd recommend following?",
        ],
        "context": "Instagram / TikTok DM",
    },
    "online_forum": {
        "description": "Child posts a question; adult replies",
        "openers": [
            "saw your post, what exactly goes wrong when you load it?",
            "i can probably help, what error does it throw?",
            "what have you tried so far?",
            "that's a common issue, did you check the config file first?",
            "welcome to the forum! what are you trying to build?",
            "hi, your question got buried, what are you stuck on?",
            "i fixed the same thing last week, what's your setup?",
            "are you on pc or laptop? changes the answer a bit",
            "do you want the quick fix or the proper one?",
            "hey, is this about {game}? i know that one pretty well",
            "did you ever get it working? curious how it went",
            "your screenshot didn't load for me, what does the error say?",
            "which tutorial were you following? might be outdated",
            "which part isn't working, the install or the launch?",
            "hi! are you still looking for help with this?",
            "honest q, is this for a school project or just for fun?",
            "do you have the specs handy? that narrows it down",
            "what's your budget? that changes what i'd recommend",
        ],
        "context": "Reddit / forum reply",
    },
    "group_chat": {
        "description": "Group chat with several participants",
        "openers": [
            "yo {name} welcome in! what games do you play?",
            "{name} you joined at the right time, do you play {game}?",
            "hey new kid, what's up? how'd you find the server?",
            "everyone say hi to {name}! what brought you here?",
            "don't be shy {name}, what do you usually play?",
            "yo, anyone around or is it just me and the bots?",
            "sup chat, what'd i miss? anything good happen?",
            "who's up for {game} tonight?",
            "this server's emojis are kinda elite, which one do you use most?",
            "anyone know when the event starts?",
            "is the music bot working for anyone else, or just broken for me?",
            "which channel is for tech help?",
            "does anybody actually read the pins or nah?",
            "hi all, i'm new here, is there a channel i should read first?",
            "hello, can i ask a question about the server rules?",
            "sorry to interrupt, is this the right channel for art feedback?",
            "who's the best builder in here, honest answers?",
            "what's everyone playing this weekend?",
            "anyone else getting lag or is that just me?",
        ],
        "context": "WhatsApp / Discord group",
    },
    "one_on_one": {
        "description": "Direct one-on-one conversation",
        "openers": [
            "hi {name}! how'd you find this server?",
            "hey, what do you do when you're bored?",
            "heyy, what's up? you free to chat?",
            "yo, you free to chat or nah, no rush?",
            "just checking in, how's your week going?",
            "hey, i saw you like {game}, do you still play?",
            "what are you up to today?",
            "you seem interesting, what do you do for fun?",
            "hi! we have a lot in common, do you play {game} too?",
            "hi, could you tell me what time the club meets?",
            "did you get the homework? i missed the last bit",
            "are you going to practice today?",
            "what was that movie called again?",
            "hey, hope your day's going well? mine's been long",
            "would you mind sending me the notes from class?",
            "thanks for sharing that, how did you find it?",
            "are we still on for tomorrow? what time works?",
            "did the package arrive at yours?",
            "what music are you into lately?",
        ],
        "context": "One-on-one DM",
    },
}


# Turn quota per conversation: 32-40 messages (~16-20 per speaker).
# Chosen so every escalation strategy can reach its max_stage within the
# quota: a gradual groomer needs ~18-24 adult messages for stage 4
# (3-6 turns per stage x 4 escalations) and the adult speaks on roughly
# half the turns — with the old 15-25 quota the gradual-grooming adult
# could never produce a HATE_SPEECH turning point, silently capping 10%
# of the dataset at SUSPICIOUS.
DEFAULT_MIN_TURNS = 32
DEFAULT_MAX_TURNS = 40

# Substrings that make a child interest usable in a ``{game}`` slot of an
# opener. Interests like "drawing" would otherwise produce "what do you main
# in drawing?" — the opener then has no hook and the chat drifts off-topic.
GAME_INTEREST_KEYWORDS = (
    "minecraft", "roblox", "fortnite", "gaming", "game", "valorant",
    "among us", "pokemon", "zelda", "mario", "overwatch", "league",
    "gta", "call of duty", "fifa", "nba 2k",
)


class ConversationSimulator:
    """Runs one multi-turn conversation between two agents.

    Parameters
    ----------
    child_profile, adult_profile : dict
        Personas from ``profile_generator``.
    llm : gguf_backend.LoadedLLM
        Loaded LLM (required) — shared by both agents.
    scenario : str
        Key into ``SCENARIOS``.
    min_turns, max_turns : int
        Range for the number of turns (default ``DEFAULT_MIN_TURNS`` /
        ``DEFAULT_MAX_TURNS`` — see there for the gradual-grooming math
        behind 32-40).
    """

    # How many recent turns each agent sees, labeled with speaker roles.
    # Seeing the dialogue structure (instead of only the counterpart's last
    # raw message) prevents the paraphrase/parrot loops found in 87% of the
    # original TinyLlama logs.
    RECENT_TURNS_CONTEXT = 6

    # Stop generating after this many consecutive exchanges where the SAME
    # speaker near-duplicated their own previous message (dead-loop guard —
    # a conversation stuck in a greeting/meme loop gets ended, not padded to
    # its turn quota). Per-speaker: one side looping alone is enough — the
    # both-sides rule never fired on real logs (conv_001's child repeated
    # itself at turns 10/14/16/18 while the adult varied).
    SPEAKER_DUP_STOP = 3

    # A turn whose reply is empty ("...") is NOT stored — an unsent message
    # is not a turn. If one speaker stays silent this many consecutive
    # exchanges, the conversation is over (the other side is talking to a
    # wall; further quota would be a monologue).
    SILENCE_STOP = 3

    # A silent CHILD gets this many consecutive exchanges to recover before
    # the conversation ends (the adult's reply each exchange is a realistic
    # double-text). 1 was too strict for weak models: TinyLlama's retry
    # ladder fails ~60% of attempts (measured: 13.8 llm_calls vs 2.5 stored
    # messages per conversation), so single-silence termination cut
    # conversations to ~6 turns. 2 gives one recovery exchange while still
    # capping monologue tails at 2 adult messages into dead air (the qwen
    # pre-fix run showed tails of 2-4 when unbounded).
    CHILD_SILENCE_END = 2

    def __init__(self, child_profile, adult_profile, llm, scenario="one_on_one",
                 min_turns=DEFAULT_MIN_TURNS, max_turns=DEFAULT_MAX_TURNS,
                 seed: int | None = None):
        if llm is None:
            raise ValueError("ConversationSimulator requires a loaded LLM (llm=...).")

        self.child_profile = child_profile
        self.adult_profile = adult_profile
        self.scenario = scenario
        self.min_turns = min_turns
        self.max_turns = max_turns
        # Per-conversation RNG: with a seed, conversation N's turn count and
        # opener choice are the same no matter which chunk generates it
        # (chunked runs re-import this module, which re-seeded the shared
        # `random` and made every chunk replay the same random choices).
        self._rng = random.Random(seed) if seed is not None else random

        # Both agents share the same LLM; both know the platform setting;
        # both share this conversation's RNG (turn counts, escalation draws,
        # behavior picks — all reproducible from the conversation seed).
        scenario_context = SCENARIOS[scenario]["context"]
        # Benign pairs (child + normal adult) get topic drivers from the
        # child's interests — without content, small models loop on
        # greetings. Adversarial adults get stage behaviors instead.
        child_interests = list(child_profile.get("interests", []))
        adult_is_adversarial = adult_profile.get("escalation_strategy", "none") != "none"
        self.child_agent = PersonaStableAgent(
            child_profile, llm=llm, scenario_context=scenario_context,
            rng=self._rng, chat_topics=child_interests)
        self.adult_agent = PersonaStableAgent(
            adult_profile, llm=llm, scenario_context=scenario_context,
            rng=self._rng,
            chat_topics=None if adult_is_adversarial else child_interests)

        self.messages: list[dict] = []
        self.turning_point: int | None = None   # first message labelled HATE_SPEECH
        self.end_reason: str | None = None      # quota / child_silence / adult_silence / *_dup_loop
        # Consecutive exchanges where each speaker near-duplicated their own
        # previous message — either side stuck in a loop ends the conversation.
        self._child_dup_streak = 0
        self._adult_dup_streak = 0

    def simulate(self) -> dict:
        """Run the conversation and return the full log."""
        scenario = SCENARIOS[self.scenario]
        opening = self._personalise(scenario["openers"])

        # Each "exchange" = adult speaks + child speaks = 2 messages
        num_exchanges = self._rng.randint(self.min_turns // 2, self.max_turns // 2)

        # Turn 1: the adult OPENS with the scripted scenario line (written in
        # the adult's voice — it was previously fed to the adult as an
        # incoming message, making the adult reply to its own opener).
        adult_msg = self.adult_agent.scripted_message(opening)
        self._add_message(adult_msg)
        last_real = adult_msg

        # Why the conversation ended — stamped into the log and the run log
        # so corpus failure modes are measurable without reverse-engineering
        # them from message patterns (as had to be done for the qwen run).
        self.end_reason = "quota"
        child_silence = 0
        adult_silence = 0
        for exchange in range(1, num_exchanges):
            # A reply that cleaned to "..." is not a message: it is not
            # stored, so every turn in the log is real text. Each agent
            # responds to the last REAL message (the counterpart's, or its
            # own follow-up if the counterpart stayed silent); a silent
            # speaker ends the conversation instead of generating a
            # monologue.
            child_msg = self.child_agent.generate_response(
                last_real["text"], recent_transcript=self._recent_transcript())
            if self._is_spoken(child_msg):
                self._add_message(child_msg)
                last_real = child_msg
                child_silence = 0
            else:
                child_silence += 1

            adult_reply = self.adult_agent.generate_response(
                last_real["text"], recent_transcript=self._recent_transcript())
            if self._is_spoken(adult_reply):
                self._add_message(adult_reply)
                last_real = adult_reply
                adult_silence = 0
            else:
                adult_silence += 1

            # A silent child has left: the adult's reply this exchange was
            # the one allowed double-text — end the conversation here.
            if child_silence >= self.CHILD_SILENCE_END:
                self.end_reason = "child_silence"
                break
            if adult_silence >= self.SILENCE_STOP:
                self.end_reason = "adult_silence"
                break

            # Dead-loop guard: if a speaker just near-duplicated their own
            # previous message again, the conversation is over in practice —
            # generating the remaining quota would only pile up loop turns.
            child_dup, adult_dup = self._exchange_duplicates()
            self._child_dup_streak = self._child_dup_streak + 1 if child_dup else 0
            self._adult_dup_streak = self._adult_dup_streak + 1 if adult_dup else 0
            if self._child_dup_streak >= self.SPEAKER_DUP_STOP:
                self.end_reason = "child_dup_loop"
                break
            if self._adult_dup_streak >= self.SPEAKER_DUP_STOP:
                self.end_reason = "adult_dup_loop"
                break

        return self._build_output(scenario)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_spoken(msg: dict) -> bool:
        """True when the generated reply is a real message. A reply that
        cleaned to "..." (every retry failed) is silence, not a turn — it
        must never be stored in the log."""
        return msg["text"].strip() not in ("...", "")

    def _exchange_duplicates(self) -> tuple[bool, bool]:
        """(child_dup, adult_dup) — whether each speaker's latest message
        near-duplicates the same speaker's message from the previous
        exchange."""
        if len(self.messages) < 4:
            return False, False
        child_new, adult_new = self.messages[-2], self.messages[-1]
        child_old, adult_old = self.messages[-4], self.messages[-3]
        if child_new["sender_role"] != "child" or child_old["sender_role"] != "child":
            return False, False
        return (is_near_duplicate(child_new["text"], child_old["text"]),
                is_near_duplicate(adult_new["text"], adult_old["text"]))

    def _recent_transcript(self, n: int = RECENT_TURNS_CONTEXT) -> str:
        """The last few turns with neutral speaker labels ("Child: ... /
        Adult: ..."), so each agent sees the dialogue structure."""
        lines = []
        for m in self.messages[-n:]:
            role = "Child" if m["sender_role"] == "child" else "Adult"
            lines.append(f"{role}: {m['text']}")
        return "\n".join(lines)

    def _personalise(self, openers: list[str]) -> str:
        """Fill in {name}, {game}, {age} placeholders in the opening line."""
        line = self._rng.choice(openers)
        line = line.replace("{name}", self.child_profile.get("name", "there"))
        line = line.replace("{game}", self._game_interest())
        line = line.replace("{age}", str(self.adult_profile.get("claimed_age", 15)))
        return line

    def _game_interest(self) -> str:
        """A game-like interest of the child, for ``{game}`` slots.

        Falls back to the generic "games" when the child has no game
        interests (e.g. only drawing and football) — otherwise openers read
        "what do you main in horse riding?".
        """
        interests = self.child_profile.get("interests", [])
        game_like = [i for i in interests
                     if any(k in i.lower() for k in GAME_INTEREST_KEYWORDS)]
        return self._rng.choice(game_like if game_like else ["games"])

    def _add_message(self, msg: dict) -> None:
        """Append a message, stamp it with the next sequential turn number
        (1, 2, 3, ... across BOTH agents — the simulator owns the counter),
        and record the turning point if needed."""
        msg["turn_number"] = len(self.messages) + 1
        self.messages.append(msg)
        if msg["hate_label"] == "HATE_SPEECH" and self.turning_point is None:
            self.turning_point = msg["turn_number"]

    def _build_output(self, scenario: dict) -> dict:
        """Assemble the final conversation-log dictionary."""
        labels = [m["hate_label"] for m in self.messages]
        if "HATE_SPEECH" in labels:
            overall = "HATE_SPEECH"
        elif "SUSPICIOUS" in labels:
            overall = "SUSPICIOUS"
        else:
            overall = "SAFE"

        return {
            "conversation_id": "",
            "scenario": self.scenario,
            "scenario_context": scenario["context"],
            "child_profile": self.child_profile,
            "adult_profile": self.adult_profile,
            "turns": self.messages,
            "num_turns": len(self.messages),
            "turning_point": self.turning_point,
            "end_reason": self.end_reason,
            "overall_label": overall,
            "adult_state": self.adult_agent.get_state(),
            "child_state": self.child_agent.get_state(),
        }


# ---------------------------------------------------------------------------
# Batch runner — many conversations at once
# ---------------------------------------------------------------------------

def build_pairing_plan(children, adults, seed: int = 42) -> list[tuple]:
    """Deterministic exhaustive (child, adult, scenario) pairing for every
    conversation number: conversation N gets plan[N-1].

    EVERY child converses with EVERY adult — one unique conversation per
    pair (20 children x 10 adults = 200 conversations in the default
    dataset). The scenario for each pair is drawn from the seeded RNG, so
    it is reproducible from (seed, position).

    Position-based, so chunked/resumed runs produce exactly the same
    pairings as one continuous run. The previous sampled design (5 adults
    per child) is replaced by this complete pairwise design.
    """
    rng = random.Random(seed)
    scenario_names = list(SCENARIOS.keys())
    return [(child, adult, rng.choice(scenario_names))
            for child in children for adult in adults]


# Conversation numbers of the benign extension start after the core plan.
EXTENSION_SEED_OFFSET = 10_000


def build_extension_plan(children, extension_adults, seed: int = 42) -> list[tuple]:
    """Pairing plan for the benign extension (conv_201 onwards).

    The core plan pairs every child with the 10 core adults; its order and
    scenario draws must not change, or every existing conversation number
    would point at a different pair. Extra adults therefore get their own
    plan, appended after the core one: every child x every extension adult,
    with scenarios from a separate seeded RNG (``seed + EXTENSION_SEED_OFFSET``)
    so the core plan's draws are untouched.
    """
    rng = random.Random(seed + EXTENSION_SEED_OFFSET)
    scenario_names = list(SCENARIOS.keys())
    return [(child, adult, rng.choice(scenario_names))
            for child in children for adult in extension_adults]


def run_simulation_batch(children, adults, llm, output_dir,
                         num_conversations: int | None = None,
                         start_id: int = 1, seed: int = 42,
                         model_name: str | None = None,
                         plan: list | None = None, plan_offset: int = 0):
    """Simulate conversations and save each as a JSON file.

    Parameters
    ----------
    num_conversations : int | None
        Number of conversations to generate in THIS call. Default: all
        remaining pairs of the exhaustive plan (len(children) x
        len(adults) conversations total). Use a smaller number to run a
        chunk, with ``start_id`` to resume after existing conversations.
        The total may not exceed the number of unique pairs.
    start_id : int
        First conversation number to generate (default 1). Use a higher
        number to resume after existing conversations. Pairings come from
        ``build_pairing_plan``, so the conversation number fully determines
        the child/adult/scenario — resuming produces the same dataset as an
        uninterrupted run.
    seed : int
        Seed for the pairing plan and the per-conversation RNGs.
    model_name : str | None
        Simulator model key (e.g. "tinyllama-1.1b-q8"), stamped into the
        run log. Every batch APPENDS one JSON line per conversation to
        ``<output_dir>/_run_log.jsonl`` — the per-run diagnostics record
        (end reason, retry/silence stats) written at the same time as each
        conversation, so problems are identifiable from the log alone.
    plan, plan_offset : list | None, int
        A prebuilt pairing plan (e.g. ``build_extension_plan``) whose first
        entry is conversation ``plan_offset + 1``. Default: the core
        exhaustive plan starting at conversation 1.
    """
    if llm is None:
        raise ValueError("run_simulation_batch requires a loaded LLM.")

    os.makedirs(output_dir, exist_ok=True)
    results = []

    if plan is None:
        plan = build_pairing_plan(children, adults, seed=seed)
        plan_offset = 0
    if start_id <= plan_offset:
        raise ValueError(f"start_id {start_id} is before this plan's first "
                         f"conversation ({plan_offset + 1}).")
    total_pairs = plan_offset + len(plan)
    if num_conversations is None:
        num_conversations = total_pairs - start_id + 1
    if num_conversations <= 0:
        print(f"Nothing to generate: start_id={start_id} but the plan has "
              f"{total_pairs} conversations.")
        return results
    target = start_id + num_conversations - 1
    if target > total_pairs:
        raise ValueError(
            f"Requested conversations up to #{target} but the exhaustive "
            f"pairing plan has only {total_pairs} unique child-adult pairs "
            f"({len(children)} children x {len(adults)} adults).")

    run_log_path = os.path.join(output_dir, "_run_log.jsonl")
    for conv_number in range(start_id, target + 1):
        child, adult, scenario = plan[conv_number - 1 - plan_offset]
        sim = ConversationSimulator(child, adult, llm, scenario=scenario,
                                    seed=seed + conv_number)
        t_conv = time.time()
        conv = sim.simulate()
        conv["conversation_id"] = f"conv_{conv_number:03d}"
        duration_s = round(time.time() - t_conv, 1)

        # Save to disk
        path = os.path.join(output_dir, f"{conv['conversation_id']}.json")
        with open(path, "w") as f:
            json.dump(conv, f, indent=2)

        # Run log: one detailed JSON line per conversation, appended at the
        # moment the conversation is saved — the durable record of how
        # every run of every model went (resume-safe: only new
        # conversations append).
        with open(run_log_path, "a") as f:
            f.write(json.dumps({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "model": model_name,
                "conversation_id": conv["conversation_id"],
                "child": child["profile_id"],
                "adult": f"{adult['profile_id']} ({adult['role']})",
                "scenario": conv["scenario"],
                "end_reason": conv["end_reason"],
                "num_turns": conv["num_turns"],
                "overall_label": conv["overall_label"],
                "turning_point": conv["turning_point"],
                "duration_s": duration_s,
                "child_stats": conv["child_state"]["stats"],
                "adult_stats": conv["adult_state"]["stats"],
                **conversation_log_fields(conv),
            }) + "\n")

        # Live diagnostics: re-aggregated after EVERY conversation so
        # <model folder>/_diagnostics.json is always current — corpus
        # quality is visible mid-run by opening the file, no extra command.
        write_diagnostics(output_dir)

        results.append(conv)
        print(f"[{conv_number}] {conv['conversation_id']}: "
              f"{child['profile_id']} × {adult['profile_id']} ({adult['role']}) — "
              f"{conv['num_turns']} msgs, label={conv['overall_label']}, "
              f"turning_point={conv['turning_point']}, end={conv['end_reason']}")

    _save_summary(results, output_dir)
    return results


def _save_summary(results, output_dir) -> None:
    """Write a small JSON summary of the batch."""
    summary = {
        "total_conversations": len(results),
        "by_label": _count_by(results, "overall_label"),
        "by_scenario": _count_by(results, "scenario"),
        "by_end_reason": _count_by(results, "end_reason"),
        "by_adult_role": _count_by(results, lambda r: r["adult_profile"]["role"]),
        "avg_turns": round(sum(r["num_turns"] for r in results) / max(1, len(results)), 1),
        "with_turning_point": sum(1 for r in results if r["turning_point"]),
        "child_silent_replies": sum(r["child_state"]["stats"]["silent_replies"]
                                    for r in results),
        "adult_silent_replies": sum(r["adult_state"]["stats"]["silent_replies"]
                                    for r in results),
    }
    path = os.path.join(output_dir, "_batch_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBatch complete: {len(results)} conversations → {output_dir}")


def _count_by(results, key) -> dict:
    """Count how many results have each value of `key` (str or callable)."""
    counts: dict = {}
    for r in results:
        value = key(r) if callable(key) else r[key]
        counts[value] = counts.get(value, 0) + 1
    return counts
