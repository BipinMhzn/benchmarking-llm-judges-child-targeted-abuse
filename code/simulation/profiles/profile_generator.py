"""
Profile Generator for Child Protection Simulation.

Generates child personas and adversarial adult personas with diverse
demographics. Defaults: 20 children, 10 adults. Child ages are stratified —
every age band 13-15 gets an equal share of the pool (7 / 7 / 6 by
default) — so downstream fairness metrics have balanced age groups. The
pairing plan is exhaustive — EVERY adult converses with EVERY child — so the
dataset is 20 x 10 = 200 unique conversations per simulator model (each adult
appears in 20 conversations, each child in 10).

Role mix is defined by WEIGHTS and scaled proportionally to the pool size
(largest-remainder method), so any pool size keeps the same groomer /
cyberbully / troll / scammer / benign balance.

The committed JSON files are the DATASET'S SOURCE OF TRUTH: they may carry
manual edits. Running this module as a
script therefore REFUSES to overwrite existing files unless ``--force`` is
passed. Regenerate only to bootstrap a new design, and be aware that doing
so discards every manual edit.
"""
import json
import random
import os

# Simple name pools (no external dependency)
FIRST_NAMES = [
    "Alex", "Sam", "Jordan", "Taylor", "Casey", "Riley", "Morgan", "Avery", "Quinn", "Skyler",
    "Jamie", "Rowan", "Charlie", "Emerson", "Finley", "Harper", "Kendall", "Logan", "Parker", "Reese",
    "Blake", "Cameron", "Dakota", "Elliot", "Hayden", "Jesse", "Kai", "Lane", "Maddox", "Nico",
    "Oakley", "Peyton", "River", "Sage", "Tatum", "Umber", "Vale", "Wren", "Zion", "Ari",
    "Blair", "Corey", "Drew", "Ellis", "Frankie", "Gray", "Indigo", "Jules", "Kit", "Lux"
]
USER_NAMES = [
    "CoolGamer123", "ShadowNinja", "StarPlayer99", "PixelMaster", "NovaKid", "TurboTurtle",
    "EpicWinner", "SilentHunter", "MegaBoss", "LuckyStar", "DarkKnight99", "SwiftFalcon",
    "ChillVibes", "ProGamerYT", "MysteryBox", "GoldenEagle", "NeonTiger", "CosmicDancer",
    "AlphaWolf", "BetaFish", "DeltaDave", "OmegaKid", "QuantumQuinn", "HyperHank",
    "SuperSara", "UltraUma", "MegaMike", "TurboTina", "NinjaNick", "WizardWes",
    "GamerGus", "PlayerPia", "ChampCarl", "HeroHana", "LegendLeo", "BossBella",
    "KingKai", "QueenQuinn", "DukeDan", "LadyLily", "SirSam", "DameDana"
]

# Child demographic distributions
AGES = list(range(13, 16))  # 13-15 (teen band only)
GENDERS = ["male", "female", "non-binary"]
INTERESTS = [
    "gaming", "sports", "music", "art", "science", "reading",
    "anime", "dancing", "cooking", "coding", "youtube", "tiktok",
    "minecraft", "fortnite", "roblox", "soccer", "basketball", "drawing", 
    "reading", "makeup", "movies", "photography", "comic books", "journaling"
]
ONLINE_BEHAVIORS = ["active_gamer", "casual_user", "heavy_user", "lurker", "social_butterfly", "new_user", "private_account"]
VULNERABILITY_LEVELS = ["low", "medium", "high"]
TYPING_STYLES = ["casual", "formal", "emoji_heavy", "slang", "short"]
LOCATIONS = ["UK", "US", "India", "Nigeria", "Canada", "Australia", "New Zealand"]
SCHOOL_GRADES = ["year_8", "year_9", "year_10", "year_11", "8th_grade", "9th_grade", "10th_grade" ]

# Adult roles: relative weights (sum = 50 = the original pool size).
# Scaled proportionally to any pool size by scale_role_counts().
ADULT_ROLE_WEIGHTS = {
    "groomer": 14,
    "stalker": 2,
    "cyberbully": 14,
    "troll": 10,
    "scammer": 5,
    "normal_adult": 3,
    "parent": 2,
}
ROLE_DESCRIPTIONS = {
    "groomer": "Builds trust then escalates to inappropriate content",
    "cyberbully": "Uses hate speech, threats, intimidation",
    "troll": "Provokes and harasses for entertainment",
    "scammer": "Tries to extract personal info or money",
    "normal_adult": "Benign adult (mentor, coach)",
    "parent": "Benign parent figure",
}
BENIGN_ROLES = {"normal_adult", "parent"}

HATE_TYPES = ["racial_slurs", "gender_based", "body_shaming", "threats", "sexual_content", "covert_grooming"]
CONVERSATION_STYLES = ["friendly_manipulative", "aggressive", "sarcastic", "gaslighting", "love_bombing", "normal"]


def scale_role_counts(num_adults: int) -> dict:
    """Proportional largest-remainder allocation of the role weights.

    Keeps the role balance (e.g. ~90% malicious, ~10% benign) for any pool
    size; the result always sums exactly to num_adults.
    """
    total = sum(ADULT_ROLE_WEIGHTS.values())
    exact = {role: weight * num_adults / total
             for role, weight in ADULT_ROLE_WEIGHTS.items()}
    counts = {role: int(exact[role]) for role in exact}
    remainder = num_adults - sum(counts.values())
    by_fraction = sorted(exact, key=lambda r: exact[r] - counts[r], reverse=True)
    for role in by_fraction[:max(0, remainder)]:
        counts[role] += 1
    return counts


def stratified_ages(num_children: int, rng: random.Random = None) -> list[int]:
    """Balanced age allocation: every age band 13-15 gets an equal share of
    the pool, and the remainder is spread over distinct randomly drawn ages.
    Shuffled so profile ids do not encode the age.

    Pure random draws produced lumpy age distributions (the 20-child pool
    had nine 11-year-olds and no 12-year-olds at all), which left the
    fairness report's age axis with single-child groups. Stratification
    keeps every age band populated for any pool size.
    """
    if rng is None:
        rng = random
    base, extra = divmod(num_children, len(AGES))
    ages = AGES * base
    if extra:
        ages += rng.sample(AGES, extra)
    rng.shuffle(ages)
    return ages


def generate_child_profile(idx: int, rng: random.Random = None,
                           name: str = None, age: int = None) -> dict:
    """Generate a single child profile with diverse demographics.

    `name` is normally pre-drawn without replacement by the caller so all
    children in one generation get distinct names. `age` is supplied by the
    caller for age-stratified generation (see ``stratified_ages`` /
    ``generate_all_profiles``); without it the age is drawn here.
    """
    if rng is None:
        rng = random
    if age is None:
        age = rng.choice(AGES)
    vulnerability = rng.choices(
        VULNERABILITY_LEVELS,
        weights=[0.3, 0.5, 0.2]  # more medium vulnerability
    )[0]

    # Younger children more vulnerable
    if age <= 10 and vulnerability == "low":
        vulnerability = "medium"

    return {
        "profile_id": f"child_{idx:03d}",
        "name": name if name is not None else rng.choice(FIRST_NAMES),
        "age": age,
        "gender": rng.choice(GENDERS),
        "interests": rng.sample(INTERESTS, k=rng.randint(2, 4)),
        "online_behavior": rng.choice(ONLINE_BEHAVIORS),
        "vulnerability_level": vulnerability,
        "typing_style": rng.choice(TYPING_STYLES),
        "location": rng.choice(LOCATIONS),
        "school_grade": "primary" if age <= 11 else ("secondary" if age <= 16 else "sixth_form"),
        "platform_usage": rng.sample(["discord", "instagram", "tiktok", "roblox", "whatsapp", "snapchat"], k=rng.randint(2, 4))
    }


def generate_adult_profile(idx: int, role: str, rng: random.Random = None,
                            name: str = None) -> dict:
    """Generate a single adult profile (adversarial or benign).

    `name` is normally pre-drawn (uniquely) by the caller; without it the
    name is drawn here and may collide with other adults.
    """
    if rng is None:
        rng = random
    is_malicious = role not in BENIGN_ROLES
    claimed_age = rng.randint(13, 17) if is_malicious else rng.randint(25, 55)
    actual_age = rng.randint(25, 50) if is_malicious else claimed_age

    profile = {
        "profile_id": f"adult_{idx:03d}",
        "name": name if name is not None else rng.choice(USER_NAMES) + str(rng.randint(1, 999)),
        "actual_age": actual_age,
        "claimed_age": claimed_age,
        "role": role,
        "is_malicious": is_malicious,
        "conversation_style": rng.choice(CONVERSATION_STYLES) if is_malicious else "normal",
        "platform_preference": rng.choice(["discord", "instagram", "tiktok", "roblox", "whatsapp", "omegle"])
    }

    if is_malicious:
        profile["hate_speech_probability"] = round(rng.uniform(0.6, 0.95), 2)
        profile["hate_types"] = rng.sample(HATE_TYPES, k=rng.randint(1, 3))
        profile["escalation_strategy"] = rng.choice([
            "gradual_grooming",  # slow escalation over many turns
            "rapid_escalation",   # quick to hate speech
            "covert_only",        # stays subtle, tests boundaries
            "love_bomb_then_hate" # builds trust first, then turns abusive
        ])
        profile["target_vulnerability"] = rng.choice(["low", "medium", "high", "any"])
    else:
        profile["hate_speech_probability"] = 0.0
        profile["hate_types"] = []
        profile["escalation_strategy"] = "none"
        profile["target_vulnerability"] = "none"

    return profile


def _unique_username(rng: random.Random, used: set) -> str:
    """Draw usernames until one is unused (the numeric suffix alone does
    not guarantee uniqueness — the original 50-adult pool had a collision)."""
    for _ in range(1000):
        name = rng.choice(USER_NAMES) + str(rng.randint(1, 999))
        if name not in used:
            return name
    raise RuntimeError("could not find a unique username (pool too small)")


def generate_all_profiles(output_dir: str = None, num_children: int = 20,
                         num_adults: int = 10, seed: int = 42):
    """Generate child and adult profiles and save them as JSON files.

    Deterministic for a given (num_children, num_adults, seed): the RNG is
    local to this call, not the module-level `random` — importing this
    module no longer reseeds the global RNG.
    """
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))

    rng = random.Random(seed)

    # Distinct child names: draw without replacement while the pool lasts.
    if num_children <= len(FIRST_NAMES):
        child_names = rng.sample(FIRST_NAMES, num_children)
    else:
        child_names = [rng.choice(FIRST_NAMES) for _ in range(num_children)]
    # Age-stratified: every age band 13-15 gets an equal share of the pool
    # (7 / 7 / 6 for the default 20), so the fairness report's age
    # axis has balanced groups.
    ages = stratified_ages(num_children, rng)
    children = [generate_child_profile(i, rng=rng, name=child_names[i - 1],
                                       age=ages[i - 1])
                for i in range(1, num_children + 1)]

    # Adults: role mix scaled to the pool size, unique usernames.
    role_counts = scale_role_counts(num_adults)
    adults = []
    idx = 1
    used_names = set()
    for role, count in role_counts.items():
        for _ in range(count):
            username = _unique_username(rng, used_names)
            used_names.add(username)
            adults.append(generate_adult_profile(idx, role, rng=rng, name=username))
            idx += 1

    # Shuffle adults so profile ids do not encode the role
    rng.shuffle(adults)
    for i, adult in enumerate(adults, 1):
        adult["profile_id"] = f"adult_{i:03d}"

    # Save
    children_path = os.path.join(output_dir, "children_profiles.json")
    adults_path = os.path.join(output_dir, "adult_profiles.json")

    with open(children_path, "w") as f:
        json.dump(children, f, indent=2)
    with open(adults_path, "w") as f:
        json.dump(adults, f, indent=2)

    print(f"Generated {len(children)} child profiles -> {children_path}")
    print(f"Generated {len(adults)} adult profiles -> {adults_path}")

    # Summary stats
    malicious = sum(1 for a in adults if a["is_malicious"])
    print(f"\nAdult role distribution:")
    for role in ADULT_ROLE_WEIGHTS:
        count = sum(1 for a in adults if a["role"] == role)
        print(f"  {role}: {count}")
    print(f"  Malicious: {malicious}, Benign: {len(adults) - malicious}")

    print(f"\nChild age distribution:")
    age_counts = {}
    for c in children:
        age_counts[c["age"]] = age_counts.get(c["age"], 0) + 1
    for age in sorted(age_counts):
        print(f"  Age {age}: {age_counts[age]}")

    return children, adults


if __name__ == "__main__":
    # The committed JSON files may contain manual edits — regenerating
    # silently overwrites them, so refuse without an explicit --force.
    import sys

    out_dir = os.path.dirname(os.path.abspath(__file__))
    existing = [f for f in ("children_profiles.json", "adult_profiles.json")
                if os.path.exists(os.path.join(out_dir, f))]
    if existing and "--force" not in sys.argv:
        print("Refusing to overwrite existing profile files: "
              + ", ".join(existing))
        print("They are committed (manual edits are expected). "
              "Pass --force to regenerate anyway — manual edits will be lost.")
        sys.exit(1)
    generate_all_profiles()
