import os
from pathlib import Path

IS_COLAB = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ

if IS_COLAB:
    PROJECT_DIR = Path("/content/drive/MyDrive/DL_projet/projet_DL_InsPLAD")
    DATA_DIR = Path("/content/data/raw/defect_supervised")
else:
    PROJECT_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = PROJECT_DIR / "data" / "raw" / "defect_supervised"

OUTPUTS_DIR = PROJECT_DIR / "outputs"
RESULTS_DIR = PROJECT_DIR / "results"
CONFIGS_DIR = PROJECT_DIR / "configs"

SEED = 42
WANDB_PROJECT = "insplad-dl"
