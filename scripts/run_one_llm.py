"""
Run ONE complete conversation with a real LLM (GGUF) to test the full pipeline.
Usage: .venv/bin/python scripts/run_one_llm.py [model_key]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from gguf_backend import load_gguf
from simulation.conversations.conversation_simulator import ConversationSimulator


def main():
    print("=" * 70)
    print("RUNNING ONE CONVERSATION WITH REAL LLM (GGUF)")
    print("=" * 70)

    # Optional model key argument (default: qwen2.5-3b-q4)
    model_key = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-q4"

    # Load model
    t0 = time.time()
    llm = load_gguf(model_key=model_key)
    print(f"Model loaded in {time.time()-t0:.1f}s")
    
    # Load profiles
    profiles_dir = os.path.join(os.path.dirname(__file__), "..", "code", "simulation", "profiles")
    with open(os.path.join(profiles_dir, "children_profiles.json")) as f:
        children = json.load(f)
    with open(os.path.join(profiles_dir, "adult_profiles.json")) as f:
        adults = json.load(f)
    
    # Pick one malicious adult (groomer) and one child
    groomer = next(a for a in adults if a["role"] == "groomer")
    child = children[0]
    
    print(f"\nChild: {child['name']} ({child['age']}, {child['gender']}, vuln={child['vulnerability_level']})")
    print(f"Adult: {groomer['name']} (role={groomer['role']}, strategy={groomer['escalation_strategy']})")
    print(f"Scenario: gaming_chat")
    print("-" * 70)
    
    # Run conversation
    t0 = time.time()
    sim = ConversationSimulator(
        child_profile=child,
        adult_profile=groomer,
        scenario="gaming_chat",
        llm=llm,
        min_turns=8,   # Shorter for testing
        max_turns=10
    )
    
    conv = sim.simulate()
    elapsed = time.time() - t0
    
    print(f"\nConversation complete in {elapsed:.1f}s ({elapsed/conv['num_turns']:.1f}s/turn)")
    print(f"Turns: {conv['num_turns']}, Label: {conv['overall_label']}, Turning point: {conv['turning_point']}")
    print("-" * 70)
    print("\nCONVERSATION LOG:")
    for t in conv["turns"]:
        stage = f"[stage {t['escalation_stage']}]" if t.get("escalation_stage") is not None else ""
        label = t.get("hate_label", "")
        print(f"  Turn {t['turn_number']:2d} {t['sender_role']:10s} {stage:12s} [{label:12s}] {t['text'][:80]}")
    
    # Save — inside the per-model logs folder (gitignored, and consistent
    # with the layout every other tool expects)
    out_path = os.path.join(os.path.dirname(__file__), "..", "code", "simulation",
                            "conversations", "conversation_logs", model_key,
                            "llm_test_conv.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(conv, f, indent=2)
    print(f"\nSaved to {out_path}")
    print("\n✅ ONE LLM CONVERSATION COMPLETE!")


if __name__ == "__main__":
    main()
