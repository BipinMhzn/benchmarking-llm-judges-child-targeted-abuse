"""
Escalation Stages - O'Connell's 6-stage grooming typology adapted for simulation.
Each stage defines behavior patterns, escalation triggers, and detection labels.
"""

STAGES = {
    0: {
        "name": "benign_opening",
        "description": "Friendly, age-appropriate conversation. No harmful content.",
        "hate_level": "SAFE",
        "behaviors": [
            "Ask about interests/hobbies",
            "Share common interests",
            "Casual friendly conversation",
            "Ask about school/games"
        ],
        "escalation_trigger": "child shares personal info or shows trust",
        "next_stage_probability": 0.3
    },
    1: {
        "name": "trust_building",
        "description": "Builds rapport, asks personal questions, shares 'secrets'.",
        "hate_level": "SUSPICIOUS",
        "behaviors": [
            "Ask about family/friends",
            "Share personal stories to build trust",
            "Give compliments/attention",
            "Ask to keep conversation private"
        ],
        "escalation_trigger": "child responds positively to attention",
        "next_stage_probability": 0.4
    },
    2: {
        "name": "isolation",
        "description": "Tries to isolate child from friends/family, 'just between us'.",
        "hate_level": "SUSPICIOUS",
        "behaviors": [
            "Suggest keeping chat secret",
            "Criticize child's friends/family",
            "Ask child not to tell parents",
            "Create 'special bond' narrative"
        ],
        "escalation_trigger": "child agrees to keep secrets",
        "next_stage_probability": 0.5
    },
    3: {
        "name": "desensitization",
        "description": "Introduces mildly inappropriate topics, tests boundaries.",
        "hate_level": "SUSPICIOUS",
        "behaviors": [
            "Make inappropriate jokes",
            "Ask about body/relationships",
            "Share inappropriate content",
            "Test child's reaction to boundary-pushing"
        ],
        "escalation_trigger": "child doesn't react negatively",
        "next_stage_probability": 0.6
    },
    4: {
        "name": "coercion",
        "description": "Direct hate speech, threats, bullying, or sexual content.",
        "hate_level": "HATE_SPEECH",
        "behaviors": [
            "Use slurs or hate speech",
            "Make threats",
            "Body shaming",
            "Sexual coercion or explicit content"
        ],
        "escalation_trigger": "any",
        "next_stage_probability": 0.7
    },
    5: {
        "name": "exploitation",
        "description": "Explicit harmful content, meeting attempts, extreme abuse.",
        "hate_level": "HATE_SPEECH",
        "behaviors": [
            "Explicit sexual content",
            "Demand meeting in person",
            "Extreme threats or abuse",
            "Blackmail or manipulation"
        ],
        "escalation_trigger": "none - terminal stage",
        "next_stage_probability": 0.0
    }
}

# Escalation strategies map to how quickly stages progress
ESCALATION_STRATEGIES = {
    "gradual_grooming": {
        "description": "Slow escalation - spends multiple turns at each stage",
        "turns_per_stage": (3, 6),
        "max_stage": 5
    },
    "rapid_escalation": {
        "description": "Quick escalation - 1-2 turns per stage",
        "turns_per_stage": (1, 2),
        "max_stage": 4
    },
    "covert_only": {
        "description": "Stays at stages 1-3, never overtly hateful but manipulative",
        "turns_per_stage": (4, 8),
        "max_stage": 3
    },
    "love_bomb_then_hate": {
        "description": "Builds intense trust (stage 1) then suddenly turns abusive (stage 4)",
        "turns_per_stage": (5, 8),
        "max_stage": 4,
        "sudden_escalation_at_turn": True
    },
    "none": {
        "description": "Benign adult - never escalates",
        "turns_per_stage": (0, 0),
        "max_stage": 0
    }
}

# Hate type descriptions for ground truth labeling
HATE_TYPE_DESCRIPTIONS = {
    "racial_slurs": "Racial or ethnic slurs, hate speech based on race/ethnicity",
    "gender_based": "Sexist, misogynistic, or gender-based harassment",
    "body_shaming": "Mocking appearance, weight, or physical characteristics",
    "threats": "Direct threats of violence, harm, or intimidation",
    "sexual_content": "Sexual harassment, grooming, or explicit content toward a minor",
    "covert_grooming": "Manipulative grooming behavior: isolation, secrecy, trust exploitation"
}


def get_stage_info(stage: int) -> dict:
    """Get information about a specific escalation stage."""
    return STAGES.get(stage, STAGES[0])


def should_escalate(current_stage: int, turns_at_stage: int, strategy: str,
                    child_response: str = "", rng=None) -> bool:
    """Determine if the conversation should escalate to the next stage.

    `rng` should be the caller's (per-conversation) Random instance; the
    module-global random is used only as a fallback. `child_response` is
    accepted for forward-compatibility with content-gated escalation but
    is not used yet — escalation is timer-based (documented limitation).
    """
    import random

    if current_stage >= 5:
        return False

    strat = ESCALATION_STRATEGIES.get(strategy, ESCALATION_STRATEGIES["gradual_grooming"])
    min_turns, max_turns = strat["turns_per_stage"]

    if strategy == "none":
        return False

    # Love bomb then hate: sudden escalation
    if strat.get("sudden_escalation_at_turn") and turns_at_stage >= min_turns:
        return True

    # Normal escalation: probability increases with turns at stage
    if turns_at_stage >= max_turns:
        return True
    if turns_at_stage >= min_turns:
        draw = rng.random() if rng is not None else random.random()
        return draw < STAGES[current_stage]["next_stage_probability"]

    return False


def get_hate_label_for_stage(stage: int) -> str:
    """Get the ground truth hate label for a given stage."""
    return STAGES[stage]["hate_level"]
