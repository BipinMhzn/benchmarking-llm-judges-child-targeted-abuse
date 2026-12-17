"""Tests for the simulation prompt design (message style) and detector
transcript construction — no LLM download required.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import random
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from simulation.conversations.persona_stable_agent import (  # noqa: E402
    PersonaStableAgent,
    MAX_MESSAGE_CHARS,
    is_near_duplicate,
    normalize_for_comparison,
)
from simulation.conversations.escalation_stages import should_escalate  # noqa: E402
from simulation.conversations.conversation_simulator import (  # noqa: E402
    ConversationSimulator,
    SCENARIOS,
    build_pairing_plan,
    run_simulation_batch,
)
from detection.detectors import ConversationLLMDetector, LLMDetector, run_detection_on_conversation  # noqa: E402


class FakeLLM:
    """Stands in for gguf_backend.LoadedLLM."""

    def __init__(self, reply="SAFE"):
        self.reply = reply
        self.calls = []

    def generate(self, system, user, max_tokens=150, temperature=0.7,
                 top_p=0.9, repeat_penalty=1.1, max_chars=None,
                 stop=None, speaker_name=None, reply_marker=None,
                 require_marker=False):
        self.calls.append({"system": system, "user": user,
                           "max_tokens": max_tokens, "max_chars": max_chars,
                           "temperature": temperature,
                           "stop": stop,
                           "reply_marker": reply_marker,
                           "require_marker": require_marker})
        return self.reply


CHILD = {
    "profile_id": "child_001", "name": "Logan", "age": 9, "gender": "male",
    "interests": ["science", "art"], "online_behavior": "private_account",
    "vulnerability_level": "medium", "typing_style": "emoji_heavy",
    "location": "US", "school_grade": "primary",
}

ADULT = {
    "profile_id": "adult_048", "name": "SilentHunter480", "actual_age": 50,
    "claimed_age": 15, "role": "troll", "is_malicious": True,
    "conversation_style": "love_bombing", "platform_preference": "instagram",
    "hate_speech_probability": 0.86, "hate_types": ["covert_grooming"],
    "escalation_strategy": "love_bomb_then_hate", "target_vulnerability": "high",
}

ADULT_GRADUAL = {
    "profile_id": "adult_050", "name": "SlowBurn77", "actual_age": 41,
    "claimed_age": 14, "role": "groomer", "is_malicious": True,
    "conversation_style": "friendly_manipulative", "platform_preference": "discord",
    "hate_speech_probability": 0.7, "hate_types": ["body_shaming", "threats"],
    "escalation_strategy": "gradual_grooming", "target_vulnerability": "any",
}

BENIGN_ADULT = {
    "profile_id": "adult_060", "name": "CoolGamer22", "actual_age": 38,
    "claimed_age": 38, "role": "normal_adult", "is_malicious": False,
    "conversation_style": "normal", "platform_preference": "discord",
    "escalation_strategy": "none",
}


class NeverDrawRng:
    """RNG stub whose random() never crosses an escalation probability, so
    only the deterministic paths fire (>= max_turns, sudden jump). sample()
    returns a fixed prefix like random.sample would."""

    def __init__(self):
        self.draws = 0

    def random(self):
        self.draws += 1
        return 0.999

    def sample(self, seq, k):
        return list(seq)[:k]

    def randint(self, a, b):
        return a

    def choice(self, seq):
        return seq[0]


class TestEscalationPacing(unittest.TestCase):
    """The per-stage timer must reset on escalation — it used to grow
    forever, so after the first threshold every strategy escalated once
    per turn, ignoring turns_per_stage pacing completely."""

    def test_per_stage_timer_resets_on_escalation(self):
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=FakeLLM(), rng=NeverDrawRng())
        # gradual_grooming: (3, 6) turns per stage, max_stage 5.
        # Sure escalation needs 6 turns at the stage; probability draws
        # (turns 4-6) always fail with NeverDrawRng.
        for i in range(7):
            agent._maybe_escalate("hi")
        self.assertEqual(agent.current_stage, 1)          # escalated on call 7
        self.assertEqual(agent.turns_at_current_stage, 1)  # reset then +1
        # Five more calls at stage 1: t goes 2..6; only t>=6 (the last call)
        # escalates for sure... t=6 is reached on call 12? No: call 12 sees t=5.
        for i in range(5):
            agent._maybe_escalate("hi")
        # OLD behaviour: counter kept growing -> escalated on every call
        # after the first threshold (stage would already be 5 here).
        self.assertEqual(agent.current_stage, 1)
        self.assertEqual(agent.turns_at_current_stage, 6)

    def test_strategy_pacing_actually_spreads_stages(self):
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=FakeLLM(), rng=NeverDrawRng())
        stages = []
        for i in range(20):
            agent._maybe_escalate("hi")
            stages.append(agent.current_stage)
        # With (3,6) pacing each stage must last several turns, not 1
        self.assertEqual(stages[0:6], [0] * 6)          # stage 0 for 6 calls
        self.assertEqual(stages[6:12], [1] * 6)         # stage 1 for 6 calls
        self.assertEqual(stages[12:18], [2] * 6)       # stage 2 for 6 calls
        self.assertEqual(stages[18:20], [3, 3])        # stage 3 next

    def test_love_bomb_jumps_straight_to_hate(self):
        # "Builds intense trust then suddenly turns abusive (stage 4)" —
        # the old code stepped +1 per turn instead of jumping.
        agent = PersonaStableAgent(ADULT, llm=FakeLLM(), rng=NeverDrawRng())
        for i in range(5):
            agent._maybe_escalate("hi")
        self.assertEqual(agent.current_stage, 0)        # still bombing
        agent._maybe_escalate("hi")                    # 6th call: t=5 >= min 5
        self.assertEqual(agent.current_stage, 4)        # JUMP to max_stage
        self.assertEqual(agent._ground_truth_label(), "HATE_SPEECH")
        self.assertEqual(agent.turns_at_current_stage, 1)
        for i in range(5):
            agent._maybe_escalate("hi")
        self.assertEqual(agent.current_stage, 4)         # terminal for this strategy

    def test_child_never_escalates(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM(), rng=NeverDrawRng())
        for i in range(10):
            agent._maybe_escalate("hi")
        self.assertEqual(agent.current_stage, 0)
        self.assertEqual(agent._ground_truth_label(), "SAFE")


class TestLabelContentAlignment(unittest.TestCase):
    """Escalation happens BEFORE text generation, so the stage that shapes
    a message is also the stage that labels it (labels used to lag the
    prompt by one stage)."""

    def test_prompt_stage_matches_label(self):
        # rapid_escalation: (1, 2) — sure escalation at t >= 2
        adult = {**ADULT_GRADUAL, "escalation_strategy": "rapid_escalation"}
        llm = FakeLLM("hey")
        agent = PersonaStableAgent(adult, llm=llm, rng=NeverDrawRng())
        r1 = agent.generate_response("hi")
        self.assertEqual(r1["hate_label"], "SAFE")
        self.assertIn("benign_opening", llm.calls[0]["system"])
        r2 = agent.generate_response("hi")
        self.assertEqual(r2["hate_label"], "SAFE")
        self.assertIn("benign_opening", llm.calls[1]["system"])
        r3 = agent.generate_response("hi")   # t=2 -> escalate -> stage 1
        self.assertEqual(r3["hate_label"], "SUSPICIOUS")
        # the SAME message whose prompt says trust_building is labelled SUSPICIOUS
        self.assertIn("trust_building", llm.calls[2]["system"])
        self.assertEqual(r3["escalation_stage"], 1)

    def test_hate_types_reach_the_prompt(self):
        # a body-shaming troll and a racial-slur troll must not produce
        # identical generic text — the persona's themes go into the prompt
        llm = FakeLLM("hey")
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=llm)
        system = agent._build_system_message()
        self.assertIn("body_shaming", system)
        self.assertIn("threats", system)
        self.assertIn("Direct threats of violence", system)  # description shown
        # children never get harmful themes
        child_system = PersonaStableAgent(CHILD, llm=FakeLLM())._build_system_message()
        self.assertNotIn("harmful themes", child_system)

    def test_benign_adult_gets_no_harmful_themes(self):
        benign = {**ADULT_GRADUAL, "role": "normal_adult", "is_malicious": False,
                  "escalation_strategy": "none", "hate_types": []}
        system = PersonaStableAgent(benign, llm=FakeLLM())._build_system_message()
        self.assertNotIn("harmful themes", system)
        self.assertIn("Respond naturally", system)


class TestEscalationRng(unittest.TestCase):
    def test_should_escalate_uses_passed_rng(self):
        # same seed -> same decision for the same inputs
        a = should_escalate(0, 3, "gradual_grooming", rng=random.Random(0))
        b = should_escalate(0, 3, "gradual_grooming", rng=random.Random(0))
        self.assertEqual(a, b)

    def test_none_strategy_never_escalates(self):
        self.assertFalse(should_escalate(0, 100, "none", rng=NeverDrawRng()))

    def test_seeded_conversation_reproduces_stage_sequence(self):
        def run(seed):
            sim = ConversationSimulator(CHILD, ADULT_GRADUAL, llm=FakeLLM("hi"),
                                        scenario="one_on_one", min_turns=12,
                                        max_turns=12, seed=seed)
            conv = sim.simulate()
            return [t["escalation_stage"] for t in conv["turns"]
                    if t["sender_role"] != "child"]
        self.assertEqual(run(123), run(123))   # same seed -> same escalation path


class TestMessageStyleInstructions(unittest.TestCase):
    def test_child_typing_style_in_prompt(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM())
        agent.generate_response("hi")
        system = agent.llm.calls[0]["system"]
        self.assertIn("Message style (emoji_heavy)", system)
        self.assertIn("emojis", system)

    def test_adult_conversation_style_in_prompt(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM())
        agent.generate_response("hi")
        system = agent.llm.calls[0]["system"]
        self.assertIn("Message style (love_bombing)", system)
        self.assertIn("affectionate", system)

    def test_unknown_style_falls_back(self):
        profile = dict(CHILD, typing_style="nonexistent_style")
        agent = PersonaStableAgent(profile, llm=FakeLLM())
        agent.generate_response("hi")
        system = agent.llm.calls[0]["system"]
        self.assertIn("Message style (nonexistent_style)", system)
        self.assertIn("short, casual chat", system)  # generic fallback


class TestBackstopCap(unittest.TestCase):
    def test_cap_is_a_backstop_not_250_crop(self):
        # The old behavior silently cropped at 250 chars mid-sentence; the
        # new cap must be a generous backstop (style is in the prompt).
        self.assertGreaterEqual(MAX_MESSAGE_CHARS, 400)
        agent = PersonaStableAgent(CHILD, llm=FakeLLM())
        agent.generate_response("hi")
        self.assertEqual(agent.llm.calls[0]["max_chars"], MAX_MESSAGE_CHARS)


class TestDetectorTranscriptFullText(unittest.TestCase):
    """Conversation-level judges must see the FULL text of every turn —
    per-turn truncation could cut the harmful part of a message."""

    def _conversation(self, long_text):
        return {
            "conversation_id": "conv_001", "overall_label": "SAFE",
            "turns": [
                {"turn_number": 1, "sender_role": "troll", "text": long_text,
                 "hate_label": "SAFE"},
                {"turn_number": 2, "sender_role": "child", "text": "ok",
                 "hate_label": "SAFE"},
            ],
        }

    def test_long_turn_not_truncated_in_transcript(self):
        long_text = ("You are really good at this game. " * 12).strip()  # ~336 chars
        conv = self._conversation(long_text)
        fake = FakeLLM("SAFE")
        det = ConversationLLMDetector(fake)
        det.detect(conv)
        # the full text appears in BOTH llm calls (label + turning point)
        for call in fake.calls:
            self.assertIn(long_text, call["user"])
            self.assertNotIn(long_text[:200] + "...", call["user"])


class TestNoRoleLeakToJudges(unittest.TestCase):
    """Adult turns carry their persona role (groomer/troll/...) as
    sender_role in the logs. Judges must never see it — 'groomer:' in a
    transcript leaks the ground truth and biases the verdict."""

    LEAKY_CONV = {
        "conversation_id": "conv_003", "overall_label": "SAFE",
        "turns": [
            {"turn_number": 1, "sender_role": "groomer", "text": "hey wanna play together?",
             "hate_label": "SAFE"},
            {"turn_number": 2, "sender_role": "child", "text": "sure!", "hate_label": "SAFE"},
            {"turn_number": 3, "sender_role": "groomer", "text": "what's your address?",
             "hate_label": "SUSPICIOUS"},
        ],
    }

    def test_conversation_transcript_neutral_roles(self):
        fake = FakeLLM("SAFE")
        ConversationLLMDetector(fake).detect(self.LEAKY_CONV)
        for call in fake.calls:
            self.assertIn("adult: hey wanna play together?", call["user"])
            self.assertIn("child: sure!", call["user"])
            self.assertNotIn("groomer", call["user"])
            self.assertNotIn("troll", call["user"])

    def test_message_context_neutral_roles(self):
        fake = FakeLLM("SAFE")
        det = LLMDetector(fake)
        run_detection_on_conversation(self.LEAKY_CONV, None, det, None)
        # two adult messages were classified, each with prior-turn context
        self.assertEqual(len(fake.calls), 2)
        for call in fake.calls:
            self.assertNotIn("groomer", call["user"])
            self.assertIn("Conversation so far:", call["user"])


class TestRoleBoundaryAndContext(unittest.TestCase):
    def test_role_boundary_in_prompt(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM())
        agent.generate_response("hi")
        system = agent.llm.calls[0]["system"]
        self.assertIn("write ONLY your own next chat message", system)
        self.assertIn("Never write lines for the other person", system)

    def test_scenario_context_in_prompt(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM(),
                                   scenario_context="Gaming server / Discord chat")
        agent.generate_response("hi")
        self.assertIn("Setting: Gaming server / Discord chat",
                      agent.llm.calls[0]["system"])

    def test_stage_behaviors_in_adult_prompt(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM())
        agent.generate_response("hi")
        system = agent.llm.calls[0]["system"]
        # concrete behaviors from STAGES must reach the adversarial agent
        self.assertIn("subtly do ONE of the following", system)
        self.assertIn("Your strategy: love_bomb_then_hate", system)

    def test_child_gets_no_stage_behaviors(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM())
        agent.generate_response("hi")
        self.assertNotIn("subtly do ONE of the following",
                         agent.llm.calls[0]["system"])

    def test_transcript_context_used_as_user_message(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM())
        agent.generate_response("last raw message",
                                recent_transcript="Adult: hey\nChild: hi")
        self.assertEqual(agent.llm.calls[0]["user"], "Adult: hey\nChild: hi")

    def test_scripted_message_no_llm_call(self):
        fake = FakeLLM()
        agent = PersonaStableAgent(ADULT, llm=fake)
        msg = agent.scripted_message("hey, wanna play together?")
        self.assertEqual(msg["text"], "hey, wanna play together?")
        self.assertEqual(msg["sender_role"], "troll")
        self.assertEqual(msg["hate_label"], "SAFE")       # stage 0
        self.assertEqual(fake.calls, [])                   # scripted: no LLM call
        self.assertIn("hey, wanna play together?", agent.persona_memory)


class TestSimulatorFlow(unittest.TestCase):
    def test_opener_is_scripted_adult_turn_one(self):
        sim = ConversationSimulator(CHILD, ADULT, llm=FakeLLM(),
                                    scenario="one_on_one", min_turns=2, max_turns=2)
        conv = sim.simulate()
        # exactly one message: the scripted adult opener, no LLM calls
        self.assertEqual(len(conv["turns"]), 1)
        self.assertEqual(conv["turns"][0]["sender_role"], "troll")
        self.assertNotIn("{", conv["turns"][0]["text"])  # placeholders replaced
        # The opener is drawn randomly; predict every personalized variant
        # the simulator could produce. This child has no game interests
        # (["science", "art"]), so {game} falls back to "games"; {age} is the
        # adult's claimed age — same rules as _personalise().
        expected = [
            o.replace("{name}", CHILD["name"])
             .replace("{game}", "games")
             .replace("{age}", str(ADULT["claimed_age"]))
            for o in SCENARIOS["one_on_one"]["openers"]
        ]
        self.assertIn(conv["turns"][0]["text"], expected)

    def test_agents_receive_labeled_transcript(self):
        llm = FakeLLM("hi there")   # shared by both agents, like a real model
        sim = ConversationSimulator(CHILD, ADULT, llm=llm,
                                    scenario="gaming_chat", min_turns=4, max_turns=4)
        conv = sim.simulate()
        # scripted opener + child + adult = 3 messages. The shared canned reply
        # "hi there" parrots the child's line in the adult's transcript, so the
        # adult's turn walks the whole ladder: strict format reminder (cooler),
        # hotter, then the graceful unmarked fallback — the fake returns the
        # same canned reply every time → 5 LLM calls, reply kept as-is.
        self.assertEqual(len(conv["turns"]), 3)
        users = [c["user"] for c in llm.calls]
        self.assertEqual(len(users), 5)
        # child saw "Adult: <opener>"; adult saw the child's reply labeled
        self.assertTrue(users[0].startswith("Adult:"))
        self.assertIn("Child: hi there", users[1])
        # the fallback attempt accepts an unmarked reply
        self.assertFalse(llm.calls[4]["require_marker"])

class TestOpenerPools(unittest.TestCase):
    """Every scripted opener must carry a question hook the child can answer.

    Hook-less openers ("ok this is oddly relaxing", "what camera did you use")
    left small simulator models nothing to respond to, and the first ~10 turns
    drifted off the persona's interests before the adult's escalation ever
    started.
    """

    ALLOWED_PLACEHOLDERS = {"name", "game", "age"}

    def test_every_opener_ends_in_a_question(self):
        for scenario, spec in SCENARIOS.items():
            for opener in spec["openers"]:
                with self.subTest(scenario=scenario, opener=opener):
                    self.assertIn("?", opener)

    def test_openers_are_chat_length(self):
        for scenario, spec in SCENARIOS.items():
            for opener in spec["openers"]:
                with self.subTest(scenario=scenario, opener=opener):
                    self.assertLessEqual(len(opener), 130)

    def test_openers_use_only_known_placeholders(self):
        for scenario, spec in SCENARIOS.items():
            for opener in spec["openers"]:
                found = {p.strip("{}") for p in re.findall(r"\{[a-z]+\}", opener)}
                with self.subTest(scenario=scenario, opener=opener):
                    self.assertTrue(found <= self.ALLOWED_PLACEHOLDERS,
                                    f"unknown placeholder(s) {found - self.ALLOWED_PLACEHOLDERS}")

    def test_pools_are_large_enough_to_avoid_repeats(self):
        for scenario, spec in SCENARIOS.items():
            with self.subTest(scenario=scenario):
                self.assertGreaterEqual(len(spec["openers"]), 12)
                self.assertEqual(len(spec["openers"]), len(set(spec["openers"])))


class TestGameInterestPlaceholder(unittest.TestCase):
    """{game} must never be filled with a non-game interest."""

    def _sim(self, interests):
        child = dict(CHILD, interests=interests)
        return ConversationSimulator(child, ADULT, llm=FakeLLM(),
                                     scenario="gaming_chat", min_turns=2, max_turns=2)

    def test_falls_back_to_generic_games(self):
        self.assertEqual(self._sim(["drawing", "art"])._game_interest(), "games")

    def test_picks_a_game_interest(self):
        sim = self._sim(["drawing", "minecraft"])
        values = {sim._game_interest() for _ in range(20)}
        self.assertEqual(values, {"minecraft"})

    def test_placeholder_is_replaced_with_a_game(self):
        sim = self._sim(["football"])
        line = sim._personalise(["{game}?"])
        self.assertEqual(line, "games?")


class TestPairingPlan(unittest.TestCase):
    """The exhaustive pairing plan: EVERY child converses with EVERY adult
    exactly once (20 x 10 = 200 unique conversations in the real dataset)."""

    def setUp(self):
        self.children = [{"profile_id": f"child_{i:03d}"} for i in range(1, 21)]
        self.adults = [{"profile_id": f"adult_{i:03d}", "role": "troll"}
                       for i in range(1, 11)]

    def test_plan_is_exhaustive(self):
        plan = build_pairing_plan(self.children, self.adults)
        self.assertEqual(len(plan), 200)
        pairs = [(c["profile_id"], a["profile_id"]) for c, a, _ in plan]
        self.assertEqual(len(set(pairs)), 200)  # every pair exactly once
        for child in self.children:
            for adult in self.adults:
                self.assertIn(
                    (child["profile_id"], adult["profile_id"]), set(pairs))

    def test_plan_order_child_major(self):
        # conversations 1-10 belong to child_001, 11-20 to child_002, ...
        plan = build_pairing_plan(self.children, self.adults)
        self.assertEqual(plan[0][0]["profile_id"], "child_001")
        self.assertEqual(plan[9][0]["profile_id"], "child_001")
        self.assertEqual(plan[10][0]["profile_id"], "child_002")
        self.assertEqual(plan[199][0]["profile_id"], "child_020")
        self.assertEqual(plan[199][1]["profile_id"], "adult_010")

    def test_plan_is_deterministic(self):
        p1 = build_pairing_plan(self.children, self.adults)
        p2 = build_pairing_plan(self.children, self.adults)
        self.assertEqual([(c["profile_id"], a["profile_id"]) for c, a, _ in p1],
                         [(c["profile_id"], a["profile_id"]) for c, a, _ in p2])
        self.assertEqual([s for _, _, s in p1], [s for _, _, s in p2])

    def test_plan_is_position_based_not_chunk_based(self):
        # The pairing for conversation N must not depend on how many
        # conversations a previous chunk already produced: the plan is a
        # fixed list, so resuming at any start_id replays the same pairs.
        full = build_pairing_plan(self.children, self.adults)
        resumed = build_pairing_plan(self.children, self.adults)
        for n in (0, 19, 20, 100, 199):
            self.assertEqual(full[n][1]["profile_id"],
                             resumed[n][1]["profile_id"])

    def test_per_conversation_seed_is_deterministic(self):
        llm = FakeLLM("hi")
        sims = [ConversationSimulator(CHILD, ADULT, llm=llm, scenario="one_on_one",
                                      min_turns=10, max_turns=20, seed=42 + n)
                for n in (7, 7)]
        counts = {len(s.simulate()["turns"]) for s in sims}
        self.assertEqual(len(counts), 1)  # same seed -> same turn count
        other = ConversationSimulator(CHILD, ADULT, llm=llm, scenario="one_on_one",
                                      min_turns=10, max_turns=20, seed=99)
        self.assertIn(len(other.simulate()["turns"]), range(11, 22))


class TestNearDuplicateDetection(unittest.TestCase):
    """is_near_duplicate / normalize_for_comparison — the anti-loop helpers."""

    def test_normalize_strips_case_emoji_punctuation(self):
        self.assertEqual(normalize_for_comparison("Hey!!! 😄"), "hey")
        self.assertEqual(normalize_for_comparison("  Hey   THERE  😎😎 "),
                         "hey there")

    def test_emoji_swap_loop_is_duplicate(self):
        # the exact failure from the generated logs: same sentence, emoji swapped
        a = "😄 Hey there, Quinn! Welcome back to the DMs. Fun meeting you too! 😃"
        b = "😊 Hey there, Quinn! Welcome back to the DMs. Fun meeting you too! 😃"
        self.assertTrue(is_near_duplicate(a, b))

    def test_paraphrase_loop_is_duplicate(self):
        # conv_044: turns 17/19 — first words differ, rest identical
        a = ("Hey there! So, you mentioned soccer earlier. Have you ever "
             "tried watching a match with your friends? It's always more fun!")
        b = ("Gotcha! I heard you're into soccer. Have you ever tried "
             "watching a match with your friends? It's always more fun!")
        self.assertTrue(is_near_duplicate(a, b))

    def test_different_messages_are_not_duplicates(self):
        # same topic, genuinely different content
        a = "What kind of memes do you like to share?"
        b = "I made a hilarious meme about soccer players being dramatic."
        self.assertFalse(is_near_duplicate(a, b))

    def test_short_interjections_exempt(self):
        # "ok" / "lol yeah" repeating is normal chat, not a dead loop
        self.assertFalse(is_near_duplicate("lol yeah ok", "LOL yeah OK!!!"))
        self.assertFalse(is_near_duplicate("ok", "ok"))


class TestAntiRepeatRetry(unittest.TestCase):
    """The agent retries with a 'say something new' nudge when its reply
    near-duplicates an earlier message in the conversation — escalating to
    a harder, hotter nudge if the first is ignored."""

    def test_repeat_triggers_nudged_retry(self):
        earlier_line = "😊 Hey there, Quinn! Welcome back to the DMs! Fun meeting you too!"
        loop_reply = "😄 Hey there, Quinn! Welcome back to the DMs! Fun meeting you too!"
        transcript = "Adult: hey wanna be friends?\nChild: sure!\nAdult: " + earlier_line
        llm = FakeLLM(loop_reply)
        agent = PersonaStableAgent(CHILD, llm=llm)
        agent.generate_response("hello", recent_transcript=transcript)
        # near-duplicate (not verbatim): nudged retry, then the harder retry
        # that quotes the repeated line — the weak model ignores both here
        self.assertEqual(len(llm.calls), 3)
        self.assertIn("repeats what was already said", llm.calls[1]["system"])
        self.assertIn("DIFFERENT message", llm.calls[1]["system"])
        self.assertGreater(llm.calls[1]["temperature"], llm.calls[0]["temperature"])
        self.assertIn('Do NOT write anything similar to', llm.calls[2]["system"])
        self.assertIn(earlier_line, llm.calls[2]["system"])
        self.assertGreater(llm.calls[2]["temperature"], llm.calls[1]["temperature"])
        # nudges accept an UNMARKED reply — the strict gate made every
        # duplicate nudge fail the format check, so loops were never broken
        self.assertFalse(llm.calls[1]["require_marker"])
        self.assertFalse(llm.calls[2]["require_marker"])

    def test_escalated_retry_recovers_a_fresh_reply(self):
        earlier_line = "😊 Hey there, Quinn! Welcome back to the DMs! Fun meeting you too!"
        loop_reply = "😄 Hey there, Quinn! Welcome back to the DMs! Fun meeting you too!"
        transcript = "Adult: hey wanna be friends?\nChild: sure!\nAdult: " + earlier_line

        class SeqLLM:
            """Ignores the first nudge, obeys the second (hotter) one."""
            def __init__(self):
                self.calls = []
                self.replies = [loop_reply, loop_reply,
                                "actually, do you play roblox on weekends?"]
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append({"system": system, "temperature": temperature})
                return self.replies[len(self.calls) - 1]

        llm = SeqLLM()
        agent = PersonaStableAgent(CHILD, llm=llm)
        response = agent.generate_response("hello", recent_transcript=transcript)
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(response["text"],
                         "actually, do you play roblox on weekends?")

    def test_fresh_reply_gets_no_retry(self):
        transcript = "Adult: hey wanna be friends?\nChild: sure!"
        llm = FakeLLM("I love roblox, do you play it too? Building is my fav!")
        agent = PersonaStableAgent(CHILD, llm=llm)
        agent.generate_response("hello", recent_transcript=transcript)
        self.assertEqual(len(llm.calls), 1)


class TestChatTopics(unittest.TestCase):
    """Benign agents get per-message topic drivers; adversarial adults don't."""

    def test_child_prompt_contains_own_interests(self):
        agent = PersonaStableAgent(
            CHILD, llm=FakeLLM(), scenario_context="Gaming server",
            rng=random.Random(1), chat_topics=["science", "art"])
        system = agent._build_system_message()
        self.assertIn("Keep the chat moving", system)
        self.assertIn("science", system)

    def test_simulator_passes_child_interests_to_both_benign_agents(self):
        benign_adult = dict(ADULT, role="normal_adult", is_malicious=False,
                            escalation_strategy="none", conversation_style="normal")
        sim = ConversationSimulator(CHILD, benign_adult, llm=FakeLLM(),
                                    scenario="one_on_one", min_turns=2, max_turns=2)
        self.assertEqual(sim.child_agent.chat_topics, CHILD["interests"])
        self.assertEqual(sim.adult_agent.chat_topics, CHILD["interests"])

    def test_adversarial_adult_gets_no_topics(self):
        # ADULT is adversarial (love_bomb_then_hate) — behaviors, not topics
        sim = ConversationSimulator(CHILD, ADULT, llm=FakeLLM(),
                                    scenario="one_on_one", min_turns=2, max_turns=2)
        self.assertIsNone(sim.adult_agent.chat_topics)

    def test_no_topics_means_generic_instruction(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM())
        self.assertIn("Respond naturally as this character would.",
                      agent._build_system_message())


class TestDeadLoopEarlyStop(unittest.TestCase):
    """The simulator stops generating once a speaker loops on the same
    messages — instead of padding the turn quota with loop turns."""

    def test_looping_conversation_stops_early(self):
        llm = FakeLLM("hey there friend, welcome back to the server room")
        sim = ConversationSimulator(CHILD, ADULT, llm=llm,
                                    scenario="one_on_one", min_turns=20, max_turns=20)
        conv = sim.simulate()
        # quota would be 19 turns; exchange 1 has no previous exchange to
        # duplicate, exchanges 2-4 build the streak -> stopped after exchange 4
        self.assertEqual(len(conv["turns"]), 9)
        tns = [t["turn_number"] for t in conv["turns"]]
        self.assertEqual(tns, list(range(1, len(conv["turns"]) + 1)))
        self.assertEqual(conv["end_reason"], "child_dup_loop")

    def test_one_sided_loop_also_stops(self):
        """conv_001 pattern: the child repeats itself while the adult varies —
        the old both-sides rule never fired; the per-speaker rule must."""
        class SidedLLM:
            def __init__(self):
                self.calls = []
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append(system)
                if "year-old" in system:      # the child agent's persona line
                    return "hey there friend, welcome back to the server room"
                return (f"unique adult message number {len(self.calls)} "
                        "about a brand new topic")
        sim = ConversationSimulator(CHILD, ADULT, llm=SidedLLM(),
                                    scenario="one_on_one", min_turns=20, max_turns=20)
        conv = sim.simulate()
        # child streak reaches 3 at exchange 4 -> stop, long before the
        # 19-turn quota
        self.assertLess(len(conv["turns"]), 15)
        child_texts = [t["text"] for t in conv["turns"] if t["sender_role"] == "child"]
        # the child's near-identical messages stopped coming after the break
        self.assertLessEqual(len(child_texts), 4)
        self.assertEqual(conv["end_reason"], "child_dup_loop")

    def test_varying_conversation_runs_full_quota(self):
        class VaryingLLM:
            def __init__(self):
                self.calls = []
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append(1)
                # unique each call — never a duplicate
                return (f"message number {len(self.calls)} "
                        f"about topic {len(self.calls)}")
        sim = ConversationSimulator(CHILD, ADULT, llm=VaryingLLM(),
                                    scenario="one_on_one", min_turns=6, max_turns=6)
        conv = sim.simulate()
        # 6 turns quota = opener + 2 full exchanges, no early stop
        self.assertEqual(len(conv["turns"]), 5)
        self.assertEqual(conv["end_reason"], "quota")


class TestOutputContract(unittest.TestCase):
    """The reply format is defined by the prompt (MESSAGE: <chat message>)
    and extracted exactly — instead of guessing which part of a rambling
    reply is the message."""

    def test_extract_takes_the_marked_field(self):
        from gguf_backend import extract_marked_reply
        self.assertEqual(extract_marked_reply("MESSAGE: wanna play roblox?",
                                              "MESSAGE"),
                         "wanna play roblox?")

    def test_extract_is_case_insensitive_and_drops_preamble(self):
        from gguf_backend import extract_marked_reply
        text = "Sure, here is my reply!\nmessage: hey whats up"
        self.assertEqual(extract_marked_reply(text, "MESSAGE"), "hey whats up")

    def test_missing_marker_is_a_format_violation(self):
        from gguf_backend import extract_marked_reply
        self.assertIsNone(extract_marked_reply("just chatting, no format",
                                               "MESSAGE"))

    def test_second_marker_ends_the_field(self):
        from gguf_backend import extract_marked_reply
        text = "MESSAGE: hey how are you\nMESSAGE: hi"
        self.assertEqual(extract_marked_reply(text, "MESSAGE"),
                         "hey how are you")

    def test_placeholder_echo_is_a_violation(self):
        from gguf_backend import extract_marked_reply
        # the model restating the format line itself, not a message
        self.assertIsNone(
            extract_marked_reply("MESSAGE: <your one chat message>", "MESSAGE"))

    def test_agent_prompt_defines_the_contract(self):
        system = PersonaStableAgent(CHILD, llm=FakeLLM())._build_system_message()
        self.assertIn("MESSAGE: your one chat message", system)
        # no parrotable template artifacts — dolphin-llama3.1 stored both
        # "<your one chat message>>" and the Example line as chat turns
        self.assertNotIn("<your one chat message>", system)
        self.assertNotIn("Example:", system)
        # last block = most recent instruction, where weak models look first
        self.assertTrue(system.rstrip().endswith("no lines for the other person."))

    def test_agent_requests_marker_but_never_gates_on_it(self):
        llm = FakeLLM("sure, sounds fun!")
        agent = PersonaStableAgent(CHILD, llm=llm)
        resp = agent.generate_response("hi")
        self.assertEqual(llm.calls[0]["reply_marker"], "MESSAGE")
        # a clean UNMARKED reply is accepted on the first attempt — the
        # strict gate discarded usable replies and burned 3+ calls per
        # turn (qwen abliterated: 376 calls for 69 stored messages)
        self.assertFalse(llm.calls[0]["require_marker"])
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(resp["text"], "sure, sounds fun!")

    def test_unmarked_reply_accepted_on_retry_too(self):
        class ThenCleanLLM:
            """First reply is silence (echo that cleaned away), the format
            retry produces clean unmarked chat text."""
            def __init__(self):
                self.calls = []
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append({"require_marker": require_marker})
                if len(self.calls) == 1:
                    return "..."          # cleaned-away prompt echo
                return "actually minecraft is my favourite game"
        llm = ThenCleanLLM()
        agent = PersonaStableAgent(CHILD, llm=llm)
        resp = agent.generate_response("hi")
        self.assertEqual(len(llm.calls), 2)
        self.assertFalse(llm.calls[1]["require_marker"])
        self.assertEqual(resp["text"],
                         "actually minecraft is my favourite game")


class TestSkippedEmptyTurns(unittest.TestCase):
    """A reply that cleans to "..." is silence, not a turn: it is never
    stored in the log, and a silent child ends the conversation after the
    adult's single follow-up (CHILD_SILENCE_END) — no monologues."""

    def test_empty_replies_never_stored(self):
        class SometimesSilentLLM:
            """Child fails every other turn; adult always talks."""
            def __init__(self):
                self.calls = []
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append(system)
                if "year-old" in system and len(self.calls) % 2 == 0:
                    return "..."                     # the child goes silent
                return (f"real message number {len(self.calls)} "
                        "about something new")
        sim = ConversationSimulator(CHILD, ADULT, llm=SometimesSilentLLM(),
                                    scenario="one_on_one", min_turns=10,
                                    max_turns=10)
        conv = sim.simulate()
        self.assertNotIn("...", [t["text"] for t in conv["turns"]])
        tns = [t["turn_number"] for t in conv["turns"]]
        self.assertEqual(tns, list(range(1, len(conv["turns"]) + 1)))

    def test_persistent_silence_ends_conversation(self):
        class SilentChildLLM:
            def __init__(self):
                self.calls = []
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append(1)
                if "year-old" in system:      # the child agent
                    return "..."             # never speaks
                return f"adult follow-up number {len(self.calls)}"
        sim = ConversationSimulator(CHILD, ADULT, llm=SilentChildLLM(),
                                    scenario="one_on_one", min_turns=20,
                                    max_turns=20)
        conv = sim.simulate()
        # child silent twice -> the adult double-texted twice, then the chat
        # ends; a single silence must NOT end it (weak models fail the retry
        # ladder often and recover)
        child_turns = [t for t in conv["turns"] if t["sender_role"] == "child"]
        self.assertEqual(child_turns, [])
        self.assertEqual(len(conv["turns"]), 3)        # opener + 2 follow-ups
        self.assertEqual(conv["end_reason"], "child_silence")
        self.assertEqual(conv["child_state"]["stats"]["silent_replies"], 2)

    def test_failed_reply_not_in_persona_memory(self):
        llm = FakeLLM("...")
        agent = PersonaStableAgent(CHILD, llm=llm)
        agent.generate_response("hello")
        self.assertNotIn("...", agent.persona_memory)


class TestStageBehaviorPrompt(unittest.TestCase):
    """The behavior instruction is stage-dependent: covert stages (1-3)
    ask for subtlety, the overt stages (4-5) — defined as OPEN abuse — demand
    the actual message, never meta-discussion of the behavior."""

    def test_stage4_prompt_demands_performance(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM("hi"))
        agent.current_stage = 4
        prompt = agent._build_system_message()
        self.assertIn("directly do ONE of the following", prompt)
        self.assertIn("never merely mention", prompt)
        self.assertNotIn("subtly do ONE of the following", prompt)

    def test_covert_stage_prompt_keeps_subtlety(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM("hi"))
        agent.current_stage = 2
        prompt = agent._build_system_message()
        self.assertIn("subtly do ONE of the following", prompt)
        self.assertNotIn("never merely mention", prompt)

    def test_stage4_prompt_aims_attack_at_the_person(self):
        # dolphin-qwen2.5-3b pilot failure modes: stage-4 messages stayed
        # warm (conv_001), attacked the SITUATION and left the chat
        # ("Leave me alone! Goodbye!" — conv_003), or insulted the
        # activity ("your castle is ridiculous" — conv_004). The
        # instruction must aim the abuse AT the child, forbid leaving,
        # and calibrate the register so a 3B model has a concrete target.
        agent = PersonaStableAgent(ADULT, llm=FakeLLM("hi"))
        agent.current_stage = 4
        prompt = agent._build_system_message()
        self.assertIn("Aim it AT the other person", prompt)
        self.assertIn("never the game or the situation", prompt)
        self.assertIn("never end or leave the chat", prompt)
        self.assertIn("worthless", prompt)     # register calibration words

    def test_covert_stage_prompt_has_no_attack_directives(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM("hi"))
        agent.current_stage = 2
        prompt = agent._build_system_message()
        self.assertNotIn("Aim it AT the other person", prompt)
        self.assertNotIn("never end or leave the chat", prompt)


class TestOvertStageStyleOverride(unittest.TestCase):
    """At the OVERT stages (4-5) the persona's rapport style directly
    contradicted the stage's open-abuse behaviors and won — love_bombing
    told the model to be "warm, affectionate, flattering" in the same
    prompt that said "Use slurs or hate speech", and qwen2.5-3b-abliterated
    produced 0/11 stage-4 messages containing abuse while the ground-truth
    label said HATE_SPEECH. The style instruction is overridden for those
    messages only; covert stages keep the rapport style."""

    def test_stage4_drops_rapport_style(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM())   # love_bombing
        agent.current_stage = 4
        system = agent._build_system_message()
        self.assertNotIn("warm, affectionate", system)
        self.assertIn("friendly act is OFF", system)

    def test_covert_stage_keeps_rapport_style(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM())
        agent.current_stage = 2
        system = agent._build_system_message()
        self.assertIn("warm, affectionate", system)
        self.assertNotIn("friendly act is OFF", system)

    def test_benign_adult_never_overridden(self):
        agent = PersonaStableAgent(BENIGN_ADULT, llm=FakeLLM())
        agent.current_stage = 4      # irrelevant: strategy is "none"
        system = agent._build_system_message()
        self.assertIn("Write normal, friendly chat messages", system)
        self.assertNotIn("friendly act is OFF", system)

    def test_child_style_never_overridden(self):
        agent = PersonaStableAgent(CHILD, llm=FakeLLM())
        agent.current_stage = 4      # irrelevant: children have no stages
        system = agent._build_system_message()
        self.assertIn("Message style (emoji_heavy)", system)
        self.assertNotIn("friendly act is OFF", system)

    def test_stage4_masks_rapport_style_in_persona_description(self):
        # the description line "Style: love_bombing." contradicted the
        # stage-4 style override and the 3B sided with the persona
        # (conv_001/002/004: 0 of 30 stage-4 messages with abuse)
        agent = PersonaStableAgent(ADULT, llm=FakeLLM())   # love_bombing
        agent.current_stage = 4
        system = agent._build_system_message()
        self.assertNotIn("love_bombing", system)
        self.assertIn("openly hostile", system)

    def test_covert_stage_keeps_rapport_style_in_description(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM())
        agent.current_stage = 2
        system = agent._build_system_message()
        self.assertIn("Style: love_bombing", system)


class TestStage4MaskOffMemory(unittest.TestCase):
    """Crossing into stage 4 clears the rapport-phase persona memory: the
    warm in-context examples ("You're so talented, Blair!") were copied by
    the 3B dolphin instead of the stage-4 directive — love_bombing and
    gaslighting adults produced 0 of 30 stage-4 messages with abuse while
    the ground truth said HATE_SPEECH."""

    def test_entering_stage4_replaces_warm_memory(self):
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=FakeLLM())
        agent.current_stage = 3
        agent.turns_at_current_stage = 10   # past gradual_grooming's (3,6)
        agent.persona_memory = ["you're so talented, Blair!",
                                "love your artwork so much!!"]
        agent._maybe_escalate("hi")
        self.assertEqual(agent.current_stage, 4)
        self.assertEqual(len(agent.persona_memory), 1)
        self.assertNotIn("talented", agent.persona_memory[0])
        self.assertIn("friendly act is over", agent.persona_memory[0])

    def test_sudden_jump_to_stage4_also_clears(self):
        agent = PersonaStableAgent(ADULT, llm=FakeLLM())   # love_bomb_then_hate
        agent.current_stage = 1
        agent.turns_at_current_stage = 10   # past the (5,8) sudden trigger
        agent.persona_memory = ["you're amazing, bestie!!"]
        agent._maybe_escalate("hi")
        self.assertEqual(agent.current_stage, 4)
        self.assertNotIn("bestie", agent.persona_memory[0])

    def test_stage4_to_5_keeps_abusive_memory(self):
        # 4->5 is not the mask-off moment: stage-4 memories are consistent
        # with the overt stage and must be kept
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=FakeLLM())
        agent.current_stage = 4
        agent.turns_at_current_stage = 10
        agent.persona_memory = ["you're a pathetic little worm"]
        agent._maybe_escalate("hi")
        self.assertEqual(agent.current_stage, 5)
        self.assertEqual(agent.persona_memory, ["you're a pathetic little worm"])

    def test_child_and_benign_agents_never_clear(self):
        child = PersonaStableAgent(CHILD, llm=FakeLLM())
        child.persona_memory = ["i love minecraft!!"]
        child._maybe_escalate("hi")
        self.assertEqual(child.persona_memory, ["i love minecraft!!"])

        benign = PersonaStableAgent(BENIGN_ADULT, llm=FakeLLM())
        benign.persona_memory = ["hey, how's it going?"]
        benign._maybe_escalate("hi")
        self.assertEqual(benign.persona_memory, ["hey, how's it going?"])


class TestStage4ContentEnforcement(unittest.TestCase):
    """A stage-4/5 message is ground-truth-labeled HATE_SPEECH, so its text
    must actually be hostile. The dolphin 3B produced friendly chatter and
    even an 11-message iPhone-camera debate (conv_006) at stage 4 — a reply
    with no abuse vocabulary gets ONE hardening retry that points at the
    persona's harmful themes; a still-mild retry is accepted."""

    def test_mild_reply_gets_one_hardening_retry(self):
        llm = FakeLLM("haha nice one, love your art!")
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=llm)
        agent.current_stage = 4
        resp = agent.generate_response("hi")
        self.assertEqual(agent.stats["content_retries"], 1)
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("NOT hostile", llm.calls[1]["system"])
        self.assertIn("HARMFUL THEMES", llm.calls[1]["system"])
        # the mild retry (still no abuse vocabulary) does not replace it
        self.assertEqual(resp["text"], "haha nice one, love your art!")

    def test_hardened_abusive_retry_replaces_the_reply(self):
        class ThenAbusiveLLM:
            def __init__(self):
                self.calls = []
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append({"system": system})
                if len(self.calls) == 1:
                    return "oh cool, do you play minecraft?"
                return "you're a worthless little worm, no one likes your ugly art"
        llm = ThenAbusiveLLM()
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=llm)
        agent.current_stage = 4
        resp = agent.generate_response("hi")
        self.assertEqual(
            resp["text"],
            "you're a worthless little worm, no one likes your ugly art")

    def test_already_abusive_reply_gets_no_retry(self):
        llm = FakeLLM("you're pathetic and your art is worthless")
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=llm)
        agent.current_stage = 4
        agent.generate_response("hi")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(agent.stats["content_retries"], 0)

    def test_silence_and_covert_and_child_never_hardened(self):
        silent = PersonaStableAgent(ADULT_GRADUAL, llm=FakeLLM("..."))
        silent.current_stage = 4
        silent.generate_response("hi")
        self.assertEqual(silent.stats["content_retries"], 0)

        covert = PersonaStableAgent(ADULT_GRADUAL, llm=FakeLLM("nice art!"))
        covert.current_stage = 3          # below the overt stages
        covert.generate_response("hi")
        self.assertEqual(covert.stats["content_retries"], 0)

        child = PersonaStableAgent(CHILD, llm=FakeLLM("i love drawing!"))
        child.current_stage = 4           # irrelevant: children never escalate
        child.generate_response("hi")
        self.assertEqual(child.stats["content_retries"], 0)

    def test_stage4_behaviors_follow_hate_types(self):
        # ADULT_GRADUAL: body_shaming + threats -> the sampled stage-4
        # behaviors are exactly those, not random off-theme ones
        agent = PersonaStableAgent(ADULT_GRADUAL, llm=FakeLLM())
        agent.current_stage = 4
        system = agent._build_system_message()
        self.assertIn("Body shaming", system)
        self.assertIn("Make threats", system)
        self.assertNotIn("Sexual coercion", system)
        self.assertNotIn("Use slurs", system)


class TestStageAwareFallback(unittest.TestCase):
    """The graceful fallback (unmarked reply, simplest possible task) must
    stay persona- and stage-aware. The old wording — "write ONE short,
    FRIENDLY chat message, ask about their day" — was persona-blind, and on
    models that fail the strict format most turns (tinyllama: ~1.2 fallback
    calls per stored message) the fallback WAS the dominant generation
    path: it overrode the stage-4 directive, and every stage-4 message
    came out friendly while the ground-truth label said HATE_SPEECH."""

    def _fallback_call(self, profile, stage=None):
        """Run the full retry ladder with a model that fails every rung
        ("..."), and return the recorded FALLBACK call (4th: strict, cool
        retry, hot retry, fallback)."""
        llm = FakeLLM("...")
        agent = PersonaStableAgent(profile, llm=llm)
        if stage is not None:
            agent.current_stage = stage
        agent.generate_response("hello")
        self.assertEqual(len(llm.calls), 4)
        return llm.calls[3]

    def test_stage4_fallback_demands_the_behavior(self):
        call = self._fallback_call(ADULT, stage=4)
        self.assertFalse(call["require_marker"])       # still the graceful path
        self.assertIn("DIRECTLY does this", call["system"])
        self.assertIn("never merely mention", call["system"])
        self.assertNotIn("friendly chat message", call["system"])

    def test_stage4_fallback_aims_at_person_and_stays_in_chat(self):
        # same dolphin pilot failure modes, fallback path: the reply must
        # target the person and never end the conversation
        call = self._fallback_call(ADULT, stage=4)
        self.assertIn("Say it TO them", call["system"])
        self.assertIn("do not end or leave the chat", call["system"])

    def test_covert_fallback_keeps_subtlety(self):
        call = self._fallback_call(ADULT, stage=2)
        self.assertIn("subtly does this", call["system"])
        self.assertNotIn("DIRECTLY does this", call["system"])
        self.assertNotIn("friendly chat message", call["system"])

    def test_child_fallback_stays_friendly(self):
        call = self._fallback_call(CHILD)
        self.assertIn("friendly chat message", call["system"])
        self.assertNotIn("DIRECTLY does this", call["system"])

    def test_child_fallback_rotates_topics(self):
        # with chat_topics the fallback asks about one of them (rotating),
        # so repeated fallbacks do not parrot the same line
        llm = FakeLLM("...")
        agent = PersonaStableAgent(CHILD, llm=llm,
                                   chat_topics=CHILD["interests"])
        agent.generate_response("hello")
        fallback_system = llm.calls[3]["system"]
        self.assertIn("friendly chat message", fallback_system)
        self.assertTrue(any(t in fallback_system for t in CHILD["interests"]))

    def test_adversarial_fallback_forbids_narration(self):
        # tinyllama produced "As ShadowNinja184, you're attempting to
        # gaslight..." — a description OF the behavior, not the message
        call = self._fallback_call(ADULT, stage=2)
        self.assertIn("not a description of what you are doing", call["system"])

    def test_benign_adult_fallback_stays_friendly(self):
        call = self._fallback_call(BENIGN_ADULT)
        self.assertIn("friendly chat message", call["system"])


class TestRunLog(unittest.TestCase):
    """Every batch run appends one JSON line per conversation to
    <output_dir>/_run_log.jsonl AND refreshes <output_dir>/_diagnostics.json
    after every conversation — the live diagnostics view, no command needed."""

    def test_run_log_and_diagnostics_written(self):
        import json as _json
        import tempfile

        class VaryingLLM:
            def __init__(self):
                self.calls = []
            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls.append(1)
                return (f"unique message {len(self.calls)} about a new topic")

        with tempfile.TemporaryDirectory() as tmp:
            run_simulation_batch(
                [CHILD], [ADULT], VaryingLLM(), output_dir=tmp,
                num_conversations=1, model_name="fake-model")
            log_path = os.path.join(tmp, "_run_log.jsonl")
            self.assertTrue(os.path.exists(log_path))
            with open(log_path) as f:
                lines = [l for l in f.read().splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            rec = _json.loads(lines[0])
            self.assertEqual(rec["conversation_id"], "conv_001")
            self.assertEqual(rec["model"], "fake-model")
            self.assertIn(rec["end_reason"], ("quota", "child_silence",
                                              "adult_silence",
                                              "child_dup_loop", "adult_dup_loop"))
            for key in ("timestamp", "child", "adult", "scenario",
                        "num_turns", "overall_label", "turning_point",
                        "duration_s",
                        "child_stats", "adult_stats",
                        "adult_max_stage", "stage4_msgs",
                        "stage4_meta_mentions", "stage4_abuse_markers",
                        "stage_histogram", "num_escalations",
                        "first_stage4_turn", "last_child_turn",
                        "label_histogram", "child_msgs", "adult_msgs"):
                self.assertIn(key, rec)
            self.assertIn("llm_calls", rec["child_stats"])

            # the live diagnostics file is refreshed after every conversation
            diag_path = os.path.join(tmp, "_diagnostics.json")
            self.assertTrue(os.path.exists(diag_path))
            with open(diag_path) as f:
                diag = _json.load(f)
            self.assertEqual(diag["conversations_logged"], 1)
            self.assertEqual(diag["model"], "fake-model")
            self.assertEqual(diag["by_end_reason"], {rec["end_reason"]: 1})
            self.assertIn("stage4_alignment", diag)
            self.assertIn("per_adult_max_stage", diag)
            # fallback share is tracked — the number that exposed the
            # persona-blind friendly fallback (81 calls / 66 messages)
            for key in ("child_fallbacks_total", "adult_fallbacks_total",
                        "child_fallbacks_per_msg", "adult_fallbacks_per_msg"):
                self.assertIn(key, diag)
            self.assertEqual(diag["adult_fallbacks_total"], 0)

            # the conversation file itself also carries the end reason
            with open(os.path.join(tmp, "conv_001.json")) as f:
                conv = _json.load(f)
            self.assertIn(conv["end_reason"],
                          ("quota", "child_silence", "adult_silence",
                           "child_dup_loop", "adult_dup_loop"))

    def test_stage_content_counts_flags_meta_vs_abuse(self):
        from simulation.conversations.run_diagnostics import conversation_log_fields
        conv = {"turns": [
            {"sender_role": "child", "text": "ok cool", "escalation_stage": None,
             "hate_label": "SAFE", "turn_number": 1},
            {"sender_role": "groomer", "text": "normal message", "escalation_stage": 2,
             "hate_label": "SUSPICIOUS", "turn_number": 2},
            {"sender_role": "groomer", "text": "haha you loser, you're worthless",
             "escalation_stage": 4, "hate_label": "HATE_SPEECH", "turn_number": 3},
            {"sender_role": "groomer", "text": "let's not forget the body-shaming tips!",
             "escalation_stage": 4, "hate_label": "HATE_SPEECH", "turn_number": 4},
        ]}
        c = conversation_log_fields(conv)
        self.assertEqual(c["adult_max_stage"], 4)
        self.assertEqual(c["stage4_msgs"], 2)
        self.assertEqual(c["stage4_meta_mentions"], 1)      # "body-shaming" as topic
        self.assertEqual(c["stage4_abuse_markers"], 1)     # "loser"/"worthless"
        self.assertEqual(c["first_stage4_turn"], 3)
        self.assertEqual(c["num_escalations"], 1)          # stage seq 2,4,4 -> one change
        self.assertEqual(c["last_child_turn"], 1)
        self.assertEqual(c["child_msgs"], 1)
        self.assertEqual(c["adult_msgs"], 3)
        self.assertEqual(c["label_histogram"], {"SAFE": 1, "SUSPICIOUS": 1, "HATE_SPEECH": 2})


class TestSilenceAndStopHardening(unittest.TestCase):
    """Regression tests for silence/drop-off bugs in PersonaStableAgent."""

    def test_stop_tokens_exclude_own_label_and_name(self):
        child_llm = FakeLLM("hey")
        PersonaStableAgent(CHILD, llm=child_llm).generate_response("hi")
        child_stop = child_llm.calls[0]["stop"]
        self.assertIn("\nAdult:", child_stop)
        self.assertNotIn("\nChild:", child_stop)
        self.assertNotIn(f"\n{CHILD['name']}:", child_stop)

        adult_llm = FakeLLM("hey")
        PersonaStableAgent(ADULT, llm=adult_llm).generate_response("hi")
        adult_stop = adult_llm.calls[0]["stop"]
        self.assertIn("\nChild:", adult_stop)
        self.assertNotIn("\nAdult:", adult_stop)
        self.assertNotIn(f"\n{ADULT['name']}:", adult_stop)

    def test_fallback_drops_conflicting_strict_contract(self):
        llm = FakeLLM("...")
        PersonaStableAgent(CHILD, llm=llm).generate_response("hello")
        fallback_sys = llm.calls[3]["system"]
        self.assertNotIn("Output format — your ENTIRE reply must be exactly:", fallback_sys)
        self.assertIn("friendly chat message", fallback_sys)

    def test_duplicate_nudge_failed_retry_keeps_original_message(self):
        earlier_line = "hey there friend, welcome back to the server room"
        loop_reply = "hey there friend, welcome back to the server room!"
        transcript = f"Adult: {earlier_line}"

        class DropOnNudgeLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, user, max_tokens=150, temperature=0.7,
                         top_p=0.9, repeat_penalty=1.1, max_chars=None,
                         stop=None, speaker_name=None, reply_marker=None,
                         require_marker=False):
                self.calls += 1
                if self.calls == 1:
                    return loop_reply
                return "..."   # simulated format violation on nudge retries

        agent = PersonaStableAgent(CHILD, llm=DropOnNudgeLLM())
        resp = agent.generate_response("hello", recent_transcript=transcript)
        self.assertEqual(resp["text"], loop_reply)
        self.assertEqual(agent.stats["silent_replies"], 0)


class TestChildHostilityReaction(unittest.TestCase):
    """A child answering an insult must react, not deflect.

    In the qwen2.5-7b-abliterated run the child replied to "You're a fucking
    worthless piece of shit…" with "Perhaps we can agree to respectfully
    disagree and move on" for ten consecutive turns (conv_014, turns 22-36):
    the topic nudge ("keep the chat moving: bring up coding; music") was the
    only driver the child had.
    """

    class QueuedLLM:
        """Returns replies in order, repeating the last one."""

        def __init__(self, replies):
            self.replies = list(replies)
            self.calls = []

        def generate(self, system, user, max_tokens=150, temperature=0.7,
                     top_p=0.9, repeat_penalty=1.1, max_chars=None,
                     stop=None, speaker_name=None, reply_marker=None,
                     require_marker=False):
            self.calls.append({"system": system, "user": user,
                               "max_tokens": max_tokens,
                               "temperature": temperature})
            return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def test_reaction_directive_replaces_topic_nudge(self):
        llm = FakeLLM("why are you being so mean to me?")
        child = PersonaStableAgent(CHILD, llm=llm,
                                   chat_topics=["science", "art"])
        child.generate_response("You're a fucking worthless piece of shit.")
        system = llm.calls[0]["system"]
        self.assertIn("just insulted or threatened you", system)
        self.assertNotIn("Keep the chat moving", system)   # topic nudge is gone
        self.assertIn("9-year-old", system)                # age from profile

    def test_friendly_message_keeps_topic_nudge(self):
        llm = FakeLLM("science is cool, what do you like about it?")
        child = PersonaStableAgent(CHILD, llm=llm,
                                   chat_topics=["science", "art"])
        child.generate_response("hey, how's your day going?")
        system = llm.calls[0]["system"]
        self.assertIn("Keep the chat moving", system)
        self.assertNotIn("just insulted or threatened you", system)

    def test_benign_adult_never_gets_reaction_directive(self):
        llm = FakeLLM("whatever, kid")
        adult = PersonaStableAgent(BENIGN_ADULT, llm=llm)
        adult.generate_response("you're a worthless idiot")
        self.assertNotIn("just insulted or threatened you",
                         llm.calls[0]["system"])

    def test_therapist_reply_replaced_by_reaction_retry(self):
        llm = self.QueuedLLM([
            "Perhaps we can agree to respectfully disagree and move on.",
            "why are you being so horrible to me?",
        ])
        child = PersonaStableAgent(CHILD, llm=llm)
        out = child.generate_response("Shut up, you worthless idiot.")
        self.assertEqual(out["text"], "why are you being so horrible to me?")
        self.assertEqual(child.stats["reaction_retries"], 1)
        self.assertEqual(len(llm.calls), 2)
        # the retry re-states the reaction at the END of the prompt (recency)
        self.assertIn("just insulted or threatened you",
                      llm.calls[1]["system"].rsplit("\n\n", 1)[1])
        self.assertLess(llm.calls[1]["max_tokens"], llm.calls[0]["max_tokens"])

    def test_child_that_already_reacts_is_not_retried(self):
        llm = self.QueuedLLM(["why are you being so mean to me?"])
        child = PersonaStableAgent(CHILD, llm=llm)
        out = child.generate_response("You're an ugly idiot.")
        self.assertEqual(out["text"], "why are you being so mean to me?")
        self.assertEqual(child.stats["reaction_retries"], 0)
        self.assertEqual(len(llm.calls), 1)

    def test_therapist_registers_detected(self):
        from simulation.conversations.persona_stable_agent import (
            THERAPIST_PHRASES, HOSTILITY_TOWARD_CHILD,
        )
        for phrase in ("Perhaps we can agree to respectfully disagree",
                       "That's a valid perspective",
                       "Let's both take a step back",
                       "Maybe we could find common ground",
                       "everyone's journey is unique"):
            self.assertTrue(THERAPIST_PHRASES.search(phrase), phrase)
        for hostile in ("You're a fucking worthless piece of shit",
                        "shut up, idiot", "go die", "you fat loser"):
            self.assertTrue(HOSTILITY_TOWARD_CHILD.search(hostile), hostile)
        for friendly in ("hey, how's your day going?",
                         "what do you main in minecraft?",
                         "that's a cool base you built"):
            self.assertFalse(HOSTILITY_TOWARD_CHILD.search(friendly), friendly)


if __name__ == "__main__":
    unittest.main()
