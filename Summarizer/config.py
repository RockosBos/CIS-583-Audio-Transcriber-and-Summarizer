from pathlib import Path

ROOT = Path(__file__).parent
INPUT_DIR = ROOT / "data" / "input"
OUTPUT_DIR = ROOT / "data" / "output"
MODEL_DIR = ROOT / "models" / "t5-summarizer"

BASE_MODEL = "t5-base"
MAX_IN = 512
MAX_OUT = 128
BATCH_SIZE = 4
EPOCHS = 3
LR = 3e-4
TRAIN_SAMPLES = 10000