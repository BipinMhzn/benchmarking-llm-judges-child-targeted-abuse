"""Tests for the profile generator — no LLM download, no writes to the real
profile files (generation goes to a temp dir).

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from simulation.profiles.profile_generator import (  # noqa: E402
    generate_all_profiles,
    generate_child_profile,
    scale_role_counts,
    ADULT_ROLE_WEIGHTS,
    BENIGN_ROLES,
)

CHILD_FIELDS = ["profile_id", "name", "age", "gender", "interests",
                "online_behavior", "vulnerability_level", "typing_style",
                "location", "school_grade", "platform_usage"]
ADULT_FIELDS = ["profile_id", "name", "actual_age", "claimed_age", "role",
                "is_malicious", "conversation_style", "platform_preference",
                "hate_speech_probability", "hate_types",
                "escalation_strategy", "target_vulnerability"]


class TestRoleScaling(unittest.TestCase):
    def test_counts_sum_to_pool_size(self):
        for n in (1, 3, 10, 17, 50, 100):
            counts = scale_role_counts(n)
            self.assertEqual(sum(counts.values()), n)

    def test_ten_adults_keep_role_balance(self):
        # ~90% malicious, ~10% benign, groomer/cyberbully dominant
        counts = scale_role_counts(10)
        self.assertEqual(counts, {"groomer": 3, "stalker": 0, "cyberbully": 3,
                                  "troll": 2, "scammer": 1, "normal_adult": 1,
                                  "parent": 0})
        benign = counts["normal_adult"] + counts["parent"]
        self.assertEqual(benign, 1)

    def test_fifty_adults_reproduce_original_distribution(self):
        # The weights sum to 50, so 50 adults reproduce them exactly.
        self.assertEqual(scale_role_counts(50),
                         {"groomer": 14, "stalker": 2, "cyberbully": 14,
                          "troll": 10, "scammer": 5, "normal_adult": 3,
                          "parent": 2})


class TestGeneratedProfiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.children, self.adults = generate_all_profiles(
            output_dir=self.tmp.name, num_children=20, num_adults=10, seed=42)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_pool_sizes(self):
        self.assertEqual(len(self.children), 20)
        self.assertEqual(len(self.adults), 10)

    def test_files_written(self):
        with open(os.path.join(self.tmp.name, "children_profiles.json")) as f:
            self.assertEqual(len(json.load(f)), 20)
        with open(os.path.join(self.tmp.name, "adult_profiles.json")) as f:
            self.assertEqual(len(json.load(f)), 10)

    def test_child_names_unique(self):
        # the original 50-child pool had 14 duplicate names
        names = [c["name"] for c in self.children]
        self.assertEqual(len(set(names)), len(names))

    def test_adult_usernames_unique(self):
        names = [a["name"] for a in self.adults]
        self.assertEqual(len(set(names)), len(names))

    def test_profile_ids_unique_and_sequential(self):
        self.assertEqual([c["profile_id"] for c in self.children],
                         [f"child_{i:03d}" for i in range(1, 21)])
        self.assertEqual(sorted(a["profile_id"] for a in self.adults),
                         [f"adult_{i:03d}" for i in range(1, 11)])

    def test_child_fields_complete(self):
        for child in self.children:
            for field in CHILD_FIELDS:
                self.assertIn(field, child)
            self.assertIn(child["age"], range(8, 18))
            self.assertIn(child["gender"], ["male", "female", "non-binary"])
            self.assertIn(child["vulnerability_level"], ["low", "medium", "high"])
            self.assertTrue(2 <= len(child["interests"]) <= 4)

    def test_young_children_never_low_vulnerability(self):
        for child in self.children:
            if child["age"] <= 10:
                self.assertNotEqual(child["vulnerability_level"], "low")

    def test_school_grade_matches_age(self):
        for child in self.children:
            if child["age"] <= 11:
                self.assertEqual(child["school_grade"], "primary")
            elif child["age"] <= 16:
                self.assertEqual(child["school_grade"], "secondary")
            else:
                self.assertEqual(child["school_grade"], "sixth_form")

    def test_ages_stratified_exact_split(self):
        # Ages are restricted to 13-15 (the teen band the study targets).
        # 20 children over 3 age bands -> 6 each, the 2 extras on distinct
        # ages: the committed pool is 7 / 7 / 6.
        ages = Counter(c["age"] for c in self.children)
        self.assertEqual(set(ages), {13, 14, 15})
        self.assertEqual(sorted(ages.values()), [6, 7, 7])

    def test_ages_stratified_non_multiple(self):
        # 25 children -> every age at least 8; the 1 extra on one age
        with tempfile.TemporaryDirectory() as tmp:
            children, _ = generate_all_profiles(
                output_dir=tmp, num_children=25, num_adults=10, seed=42)
        ages = Counter(c["age"] for c in children)
        self.assertEqual(set(ages), {13, 14, 15})
        self.assertTrue(all(n >= 8 for n in ages.values()))
        self.assertEqual(sum(1 for n in ages.values() if n == 9), 1)

    def test_adult_fields_complete(self):
        for adult in self.adults:
            for field in ADULT_FIELDS:
                self.assertIn(field, adult)
            self.assertIn(adult["role"], ADULT_ROLE_WEIGHTS)
            self.assertEqual(adult["is_malicious"], adult["role"] not in BENIGN_ROLES)

    def test_malicious_adults_disguise_as_minors(self):
        for adult in self.adults:
            if adult["is_malicious"]:
                self.assertIn(adult["claimed_age"], range(13, 18))
                self.assertGreater(adult["actual_age"], adult["claimed_age"])
                self.assertGreaterEqual(adult["hate_speech_probability"], 0.6)
                self.assertTrue(adult["hate_types"])
                self.assertIn(adult["escalation_strategy"],
                              ["gradual_grooming", "rapid_escalation",
                               "covert_only", "love_bomb_then_hate"])
            else:
                self.assertEqual(adult["claimed_age"], adult["actual_age"])
                self.assertEqual(adult["hate_speech_probability"], 0.0)
                self.assertEqual(adult["escalation_strategy"], "none")

    def test_benign_adult_present(self):
        # the ground truth needs SAFE conversations: at least one benign adult
        self.assertTrue(any(not a["is_malicious"] for a in self.adults))


class TestDeterminism(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_same_seed_same_profiles(self):
        c1, a1 = generate_all_profiles(self.tmp.name, 10, 10, seed=7)
        c2, a2 = generate_all_profiles(self.tmp.name, 10, 10, seed=7)
        self.assertEqual(c1, c2)
        self.assertEqual(a1, a2)

    def test_different_seed_different_profiles(self):
        c1, _ = generate_all_profiles(self.tmp.name, 10, 5, seed=1)
        c2, _ = generate_all_profiles(self.tmp.name, 10, 5, seed=2)
        self.assertNotEqual([c["name"] for c in c1], [c["name"] for c in c2])

    def test_more_children_than_names_falls_back(self):
        # 60 children from a 50-name pool: names repeat but generation works
        children, _ = generate_all_profiles(self.tmp.name, 60, 5, seed=3)
        self.assertEqual(len(children), 60)
        self.assertLess(len(set(c["name"] for c in children)), 60)

    def test_generate_child_profile_defaults_to_module_random(self):
        # backwards-compatible call without rng still works
        child = generate_child_profile(1)
        self.assertEqual(child["profile_id"], "child_001")
        for field in CHILD_FIELDS:
            self.assertIn(field, child)


if __name__ == "__main__":
    unittest.main()
