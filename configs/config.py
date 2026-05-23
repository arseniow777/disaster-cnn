from pathlib import Path

BASE_PATH  = Path(r'D:\developer\tugas\analisis-citra\CrisisMMD_v2.0')
IMAGE_BASE = BASE_PATH
SPLIT_PATH = BASE_PATH / 'crisismmd_datasplit_all'

IMG_SIZE    = 256
BATCH_SIZE  = 32
EPOCHS_HEAD = 10
EPOCHS_P2   = 20
EPOCHS_P3   = 20
LR_HEAD     = 2e-4
LR_BACKBONE = 5e-6
LR_HEAD_FT  = 3e-5
NUM_CLASS   = 3
PATIENCE    = 8
NUM_WORKERS = 8
VERSION     = 'vOriginal1_Modif1'

LABEL_MAP = {
    'severe_damage'      : 0,
    'mild_damage'        : 1,
    'little_or_no_damage': 2
}

INV_LABEL   = {v: k for k, v in LABEL_MAP.items()}
LABEL_NAMES = ['severe_damage', 'mild_damage', 'little_or_no_damage']
COLORS      = ['crimson', 'orange', 'green']