from pathlib import Path

BASE_PATH  = Path(r'D:\developer\tugas\analisis-citra\CrisisMMD_v2.0')
IMAGE_BASE = BASE_PATH
SPLIT_PATH = BASE_PATH / 'crisismmd_datasplit_all'

IMG_SIZE    = 256
BATCH_SIZE  = 32
EPOCHS_HEAD = 20
EPOCHS_P2   = 25
EPOCHS_P3   = 20
LR_HEAD     = 2e-4
LR_BACKBONE = 5e-6
LR_HEAD_FT  = 3e-5
NUM_CLASS   = 2 
# NUM_CLASS   = 3 
PATIENCE    = 10
NUM_WORKERS = 8  
VERSION = 'vInformative1'

# LABEL_MAP = {
#     'severe_damage'      : 0,
#     'mild_damage'        : 1,
#     'little_or_no_damage': 2
# }

# LABEL_MAP = {
#     'not_humanitarian'                       : 0,
#     'other_relevant_information'             : 1,
#     'infrastructure_and_utility_damage'      : 2,
#     'vehicle_damage'                         : 3,
#     'affected_individuals'                   : 4,
#     'rescue_volunteering_or_donation_effort' : 5,
#     'injured_or_dead_people'                 : 6,
#     'missing_or_found_people'                : 7,
# }

LABEL_MAP = {
    'informative'     : 0,
    'not_informative' : 1,
}


INV_LABEL   = {v: k for k, v in LABEL_MAP.items()}
LABEL_NAMES = list(LABEL_MAP.keys())
COLORS      = ['steelblue', 'gray']

# LABEL_NAMES = list(LABEL_MAP.keys())
# COLORS      = ['gray', 'steelblue', 'crimson', 'orange', 'gold', 'green', 'red', 'purple']

# LABEL_NAMES = ['severe_damage', 'mild_damage', 'little_or_no_damage']
# COLORS      = ['crimson', 'orange', 'green']
