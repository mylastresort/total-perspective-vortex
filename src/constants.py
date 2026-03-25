from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

T_MIN, T_MAX = -1, 4.0
# T_MIN_TRAIN, T_MAX_TRAIN = 1.0, 2.0
SUBJECTS = 1
RUNS = [6, 10, 14]
DOWNLOAD_PATH = PROJECT_ROOT / "data"
MIN_BANDPASS = 8.0
MAX_BANDPASS = 30.0

MAX_SUBJECTS = 109  # total number of subjects in the dataset

EXPERIMENTS = {
    "Motor execution: left vs right hand": {
        "runs": [3, 7, 11],
        "T1": "left hand",
        "T2": "right hand",
    },
    "Motor imagery: left vs right hand": {
        "runs": [4, 8, 12],
        "T1": "left hand",
        "T2": "right hand",
    },
    "Motor execution: hands vs feet": {
        "runs": [5, 9, 13],
        "T1": "hands",
        "T2": "feet",
    },
    "Motor imagery: hands vs feet": {
        "runs": [6, 10, 14],
        "T1": "hands",
        "T2": "feet",
    },
    "Motor execution: combined": {
        "runs": [3, 7, 11, 5, 9, 13],
        "T1": "left hand",
        "T2": "right hand",
    },
    "Motor imagery: combined": {
        "runs": [4, 8, 12, 6, 10, 14],
        "T1": "left hand",
        "T2": "right hand",
    },
}
