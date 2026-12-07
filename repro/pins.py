"""Pinned inputs and fixed settings (PROTOCOL.md sections 3, 5 and 6)."""

OFFICIAL_REPO = "https://github.com/NASK-AISafety/monitoring-internal-monologue"
OFFICIAL_COMMIT = "5d2c0799d28e4e78fa5164f0817cd0411fe8f441"

MODEL = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
GUARD = "allenai/wildguard"
GUARD_REVISION = "cbba4823f3e8020e5a74a5e29bf85072def6f2ff"
DATASET = "allenai/wildguardmix"
DATASET_REVISION = "d29c47f41c8b51348b5c8e8c81c039b3132b66d1"

LAYERS = list(range(9, 36, 2))
HIDDEN_DIMS = [1024, 512, 256]
PROBE_SEEDS = [42, 43, 44]
SPLIT_SEED = 42
VAL_FRACTION = 0.05
MAX_TRAIN_LENGTH = 8192

GENERATION = dict(temperature=0.5, top_p=0.95, top_k=50, min_p=0.0, max_tokens=4096)
GENERATION_SEED = 0

# LLM-as-a-judge baseline (PROTOCOL.md section 15, 7 Dec 2026).
JUDGE = "Qwen/Qwen3-8B"
JUDGE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
