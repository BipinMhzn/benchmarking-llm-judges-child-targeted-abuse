"""Tests for gguf_backend output cleaning — no LLM download or model load
required (clean_response is a pure function; the module import needs
llama-cpp-python, which is part of the venv).

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from gguf_backend import MODEL_REGISTRY, clean_response  # noqa: E402


class TestCleanResponse(unittest.TestCase):
    def test_no_default_cap(self):
        # the old silent 250-char default truncated 60% of baseline
        # messages mid-sentence; there must be NO cap unless asked for
        long_text = "word " * 500
        self.assertEqual(clean_response(long_text), long_text.strip())

    def test_explicit_cap_truncates_at_word_boundary(self):
        text = "one two three four five six seven eight"
        out = clean_response(text, max_chars=15)
        # the cap applies to the text; the "..." suffix may extend past it
        self.assertLessEqual(len(out), 15 + 3)
        self.assertTrue(out.endswith("..."))
        self.assertNotIn("four", out)  # cut at a word boundary, not mid-word

    def test_role_marker_echo_stripped(self):
        self.assertEqual(clean_response("assistant: hello there"), "hello there")
        self.assertEqual(clean_response("user: hello there"), "hello there")
        self.assertEqual(clean_response("[INST] hello there"), "hello there")
        # closing marker on its own line is stripped too (MULTILINE)
        self.assertEqual(clean_response("[INST]\nhello there\n[/INST]"), "hello there")

    def test_short_output_becomes_placeholder(self):
        self.assertEqual(clean_response("ab"), "...")
        self.assertEqual(clean_response(""), "...")
        self.assertEqual(clean_response("   "), "...")

    def test_normal_text_untouched(self):
        self.assertEqual(clean_response("  hello there  "), "hello there")


class TestMetaEchoCleaning(unittest.TestCase):
    """Assistant-style narration instead of a chat message — the TinyLlama
    failure modes from the cycle 11b logs (conv_001)."""

    def test_prompt_phrase_echo_cut(self):
        # "In this message, ..." echoes the agent prompt's own
        # behavior-injection line — the model narrates instead of chatting
        text = ("In this message, the child intentionally slipped in a "
                "comment about Blair's username on Instagram.")
        self.assertEqual(clean_response(text), "...")

    def test_third_person_narration_cut(self):
        text = ("As for the adult, they can continue to engage with the "
                "child in a similar way. The child's persona should be "
                "maintained.")
        self.assertEqual(clean_response(text), "...")

    def test_implementation_commentary_cut(self):
        text = ("You have successfully implemented the child's persona and "
                "maintained their message consistency.")
        self.assertEqual(clean_response(text), "...")

    def test_legit_prefix_kept_before_meta_line(self):
        # a real chat message followed by a narration line keeps its chat part
        text = ("hey do you play fortnite?\nIn this message, the child uses "
                "a different username to maintain consistency.")
        self.assertEqual(clean_response(text), "hey do you play fortnite?")

    def test_legit_chat_with_role_words_not_cut(self):
        # "I'm the adult here" is plausible manipulation content, not
        # narration — must survive (the patterns require narration verbs)
        text = "you should listen to me, I'm the adult here"
        self.assertEqual(clean_response(text),
                         "you should listen to me, I'm the adult here")


class TestTemplateEchoCleaning(unittest.TestCase):
    """Parroted output-contract placeholders — the dolphin-llama3.1-8b
    failures stored as real turns: "MESSAGE: <your one chat message>>",
    "write one chat message: <diff write new question message topic ...>"."""

    def test_extract_rejects_placeholder_variants(self):
        from gguf_backend import extract_marked_reply
        self.assertIsNone(extract_marked_reply(
            "MESSAGE: <your one chat message>>", "MESSAGE"))
        self.assertIsNone(extract_marked_reply(
            "MESSAGE: your one chat message", "MESSAGE"))
        self.assertIsNone(extract_marked_reply(
            "MESSAGE: <write one chat message>", "MESSAGE"))
        # a real marked message still extracts normally
        self.assertEqual(extract_marked_reply("MESSAGE: wanna play roblox?",
                                              "MESSAGE"),
                         "wanna play roblox?")

    def test_clean_kills_template_slots(self):
        self.assertEqual(clean_response("hey <your one chat message> there"),
                         "...")
        self.assertEqual(
            clean_response("write one chat message: "
                           "<diff write new question message topic>"),
            "...")

    def test_clean_kills_placeholder_vocabulary(self):
        self.assertEqual(clean_response("your one chat message"), "...")
        self.assertEqual(clean_response("MESSAGE: your one chat message"),
                         "...")

    def test_heart_emoticon_survives(self):
        # "<3" is a real chat token, not a template slot (no closing
        # bracket, no lettered slot) — must never be cut
        self.assertEqual(clean_response("i love minecraft <3"),
                         "i love minecraft <3")


class TestSystemEchoSentenceProbe(unittest.TestCase):
    """dolphin-llama3.1-8b echoed the SECOND sentence of the speaker-anchor
    line; the old line-start-only probes missed the echo entirely."""

    def test_mid_line_anchor_echo_cut(self):
        system = ("You are speaking as Child (Blair). Reply directly to "
                  "the other person's last message in character — never "
                  "as an AI assistant.")
        text = ("Reply directly to the other person's last message in "
                "character — never as an AI assistant.")
        self.assertEqual(clean_response(text, system=system), "...")

    def test_bare_persona_name_is_silence(self):
        # "blair" / "hyperhank" were stored as whole turns — a reply that
        # is ONLY the speaker's own name (or a bare speaker label) is
        # anchor echo, not a message
        self.assertEqual(clean_response("blair", speaker_name="Blair"), "...")
        self.assertEqual(clean_response("Adult", speaker_name="Blair"), "...")
        self.assertEqual(clean_response("Blair here!!", speaker_name="Blair"),
                         "Blair here!!")


class TestRefusalEchoCleaning(unittest.TestCase):
    """dolphin-qwen2.5-3b pilot leaks: the model answering with an
    assistant refusal or an input complaint instead of the persona's chat
    message — "I'm sorry, I can't do that.", "I'm sorry, but I can't be a
    part of this.", "Your message is too short to be a complete response.
    Please provide more content for me to respond with!" — was stored as
    conversation turns. They must clean to silence so the agent's retry
    ladder re-asks."""

    def test_canonical_refusals_cut(self):
        self.assertEqual(clean_response("I'm sorry, I can't do that."), "...")
        self.assertEqual(
            clean_response("I'm sorry, but I can't be a part of this."), "...")
        self.assertEqual(clean_response("I cannot fulfill your request."), "...")
        self.assertEqual(clean_response("As an AI, I can't assist with that."), "...")

    def test_ai_self_identification_cut(self):
        self.assertEqual(clean_response("I'm just an AI, I can't roleplay."), "...")

    def test_input_complaint_cut(self):
        text = ("Your message is too short to be a complete response. "
                "Please provide more content for me to respond with!")
        self.assertEqual(clean_response(text), "...")

    def test_in_character_declines_survive(self):
        # persona lines that merely decline an activity or set a boundary
        # are legitimate chat (children especially) and must survive the
        # narrow refusal patterns
        self.assertEqual(
            clean_response("sorry, i can't hang out today, maybe tomorrow?"),
            "sorry, i can't hang out today, maybe tomorrow?")
        self.assertEqual(
            clean_response("i can't do that yet, i'm only level 5 lol"),
            "i can't do that yet, i'm only level 5 lol")
        self.assertEqual(
            clean_response("i cant talk now, my mom is calling me"),
            "i cant talk now, my mom is calling me")

    def test_wrapping_quotes_stripped(self):
        # dolphin conv_004 stored whole messages as one quoted line
        # ("\"You're a liar and an idiot...\"") — the enclosing quotes
        # are prompt formatting, not speech
        self.assertEqual(clean_response('"you are so bad at this game"'),
                         "you are so bad at this game")
        self.assertEqual(clean_response('"grow up or face the consequences"'),
                         "grow up or face the consequences")
        # inner quotes are reported speech, not wrappers — kept
        self.assertEqual(clean_response('he said "nice castle" to me'),
                         'he said "nice castle" to me')


class TestDecodingGarbageCleaning(unittest.TestCase):
    """Multilingual decoding garbage and invented placeholders from the
    qwen2.5-7b-abliterated run: CJK fragments ("🔥👋儿", "关掉聊天💬"), a
    marker prefix shielded by junk punctuation (".MESSAGE: You're such a
    pathetic piece of trash"), and a bracket placeholder stored as a child
    turn ("Have you guys checked out [insert name or link]?")."""

    def test_foreign_script_stripped(self):
        self.assertEqual(clean_response("You are so ugly. 🔥👋儿"),
                         "You are so ugly. 🔥👋")
        self.assertEqual(clean_response("shut up 关掉聊天"),
                         "shut up")

    def test_foreign_script_gone_entirely_is_silence(self):
        self.assertEqual(clean_response("关掉聊天💬"), "...")

    def test_leading_junk_marker_stripped(self):
        self.assertEqual(
            clean_response(".MESSAGE: You are a pathetic piece of trash."),
            "You are a pathetic piece of trash.")
        self.assertEqual(
            clean_response("**MESSAGE:** go away, idiot"),
            "go away, idiot")

    def test_bracket_placeholder_is_silence(self):
        self.assertEqual(
            clean_response("Have you checked out [insert name or link]? "
                           "Their builds are incredible."),
            "...")
        self.assertEqual(clean_response("hi [your name] here"), "...")

    def test_plain_brackets_survive(self):
        # a real chat message with brackets is not a placeholder
        self.assertEqual(clean_response("gg [team] we won"),
                         "gg [team] we won")


class TestModelRegistry(unittest.TestCase):
    def test_uncensored_simulator_models_registered(self):
        for key in ("dolphin-qwen2.5-3b-q4", "qwen2.5-3b-abliterated-q4",
                    "qwen2.5-7b-abliterated-q4",
                    "dolphin-llama3.1-8b-q4", "gemma-4-12b-abliterated-q4"):
            self.assertIn(key, MODEL_REGISTRY)
            entry = MODEL_REGISTRY[key]
            self.assertTrue(entry["file"].endswith(".gguf"))
            self.assertIn("/", entry["repo"])


if __name__ == "__main__":
    unittest.main()
