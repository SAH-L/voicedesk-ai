"""
AI Voice Receptionist — entry point.

    python main.py            run the voice loop
    python main.py --check    validate config and load models, then exit
    python main.py --text     text-only REPL (no microphone or speakers)
    python main.py --seed-demo  add fictional demo bookings, then exit
    python main.py --reset-demo wipe bookings + history, re-seed, then exit
    add --profile <id> to pick a business (default: clinic)
"""

from __future__ import annotations

import sys
import threading
import time


def _banner(cfg) -> None:
    print(cfg.summary())
    issues = cfg.validate()
    if issues:
        print("  Configuration warnings:")
        for issue in issues:
            print(f"    ⚠️  {issue}")
        print()


def run_text_mode(cfg) -> int:
    """Text REPL — the same agent the voice pipeline uses, no audio."""
    from core.llm_agent import make_agent
    from core.profile import active
    from storage import db

    profile, joint = active(), None
    if profile.mode in ("nlu", "hybrid"):
        from core.nlu.joint_nlu import JointNLU, JointNLUError

        joint = JointNLU()
        try:
            joint.load(cfg.nlu.joint_nlu_model_path)
        except JointNLUError as e:
            print(f"  ❌ {e}")
            return 1

    agent = make_agent(profile, db.connect(), joint_nlu=joint)
    agent.llm.warm_up()
    print("\n💬 Text mode — type 'quit' to exit, 'reset' to start a new call.\n")

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            return 0
        if text.lower() == "reset":
            agent.reset()
            print("  [call reset]\n")
            continue

        result = agent.handle_turn(text)
        d = result.debug
        if d.get("error"):
            print(f"  ⚠️  {d['error']}")
        print(f"  [{d['intent']} state={d['state']} route={d['route']} "
              f"missing={d['missing_slots']}]")
        print(f"AI : {result.text}\n")


def run_check(cfg) -> int:
    """Validate configuration and load every model, then exit."""
    from core.pipeline import VoicePipeline

    print("Loading models...")
    t0 = time.time()
    pipeline = VoicePipeline()
    pipeline.load_models()
    print(f"\n✅ All models loaded in {time.time() - t0:.1f}s")
    print(f"   LLM      : {'configured' if __import__('core.llm', fromlist=['LLM']).LLM().is_configured else 'NOT configured'}")
    return 0


def _profile_arg(argv: list[str]) -> str:
    for i, a in enumerate(argv):
        if a == "--profile" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--profile="):
            return a.split("=", 1)[1]
    return "clinic"


def main() -> int:
    from config import cfg
    from core.profile import ProfileError, activate, load_profile

    cfg.setup_logging()
    argv = sys.argv[1:]
    args = set(argv)

    try:
        profile = load_profile(_profile_arg(argv))
    except ProfileError as e:
        print(f"❌ {e}")
        return 1
    activate(profile)

    print("=" * 62)
    print(f"  🎙️  {cfg.business.name} — AI Voice Receptionist  [profile: {profile.id}]")
    print("=" * 62)
    _banner(cfg)

    if "--seed-demo" in args:
        from storage import db

        print(f"Added {db.seed_demo_data(db.connect())} demo bookings.")
        return 0
    if "--reset-demo" in args:
        from storage import db

        print(f"Cleared all bookings and history; added {db.reset_demo_data(db.connect())} demo bookings.")
        return 0
    if "--check" in args:
        return run_check(cfg)
    if "--text" in args:
        return run_text_mode(cfg)

    from core.llm import LLM
    from core.pipeline import VoicePipeline

    threading.Thread(target=LLM().warm_up, name="llm-warmup", daemon=True).start()
    print("⏳ Loading models (first run downloads ~2GB)...")
    t0 = time.time()
    pipeline = VoicePipeline()
    try:
        pipeline.load_models()
    except Exception as e:
        print(f"\n❌ Failed to load models: {type(e).__name__}: {e}")
        return 1
    print(f"✅ Models loaded in {time.time() - t0:.1f}s\n")

    try:
        pipeline.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
