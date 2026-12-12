# Agent entry point

Before changing code in this repository, read `docs/AGENT_STANDARD.md` and `docs/HANDOFF_STATUS.md`. For product intent and constraints, consult `docs/PRODUCT_VISION_AND_FEASIBILITY.md`; for current test outcomes and known gaps, consult `docs/TEST_TRIAGE.md`.

Treat the user's latest request as authoritative. Preserve the current working tree: it contains substantial staged, unstaged, and untracked work. Do not reset, clean, checkout over, rebase, or create a worktree until the user has reviewed/committed this state. No Git remote is configured in this checkout.

Keep MidiMaster checkpoint/tokenizer compatibility (`vocab_size=852`) unless the user explicitly approves a migration. Do not retrain the model as a substitute for diagnosing inference or data issues. Run focused verification for the code changed; do not weaken or remove tests to make a run pass. Keep original MIDI/checkpoint data intact and store experiments under `eval_runs/`.
