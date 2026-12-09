"""
AI Voice Receptionist — entry point.

    python main.py            run the voice loop
    python main.py --check    validate config and load models, then exit
    python main.py --text     text-only REPL (no microphone or speakers)
"""

from __future__ import annotations

import sys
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
    """Text REPL — the same Agent the voice pipeline uses, no audio."""
    from core.agent import Agent
    from core.nlu.joint_nlu import JointNLU, JointNLUError

    joint = JointNLU()
    try:
        joint.load(cfg.nlu.joint_nlu_model_path)
    except JointNLUError as e:
        print(f"  ❌ {e}")
        return 1

    agent = Agent(joint)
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
        else:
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


def main() -> int:
    from config import cfg

    cfg.setup_logging()
    args = set(sys.argv[1:])

    print("=" * 62)
    print(f"  🎙️  {cfg.business.name} — AI Voice Receptionist")
    print("=" * 62)
    _banner(cfg)

    if "--check" in args:
        return run_check(cfg)
    if "--text" in args:
        return run_text_mode(cfg)

    from core.pipeline import VoicePipeline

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
