# minisettings.py
# Hardcode your experiment setup here.

# --- Model / config ---
CFG_PATH = r"D:\Utkarsh\Kat_mask_training\swin_unet\SwinUnet\configs\swin_tiny_patch4_window7_224_lite.yaml"  # path to the SwinUnet yaml
NUM_CLASSES = 1
IMG_SIZE = 224

# --- Pretraining (choose ONE) ---
# 1) Full authors' checkpoint (safe load; head can mismatch)
PRETRAINED_FULL_CKPT = None  # e.g., "/ckpts/authors_synapse_full.pth"
# 2) Encoder checkpoint (ImageNet Swin) used by model.load_from(config)
PRETRAINED_ENCODER_CKPT = "D:/Utkarsh/Kat_mask_training/swin_unet/ckpt/swin_tiny_patch4_window7_224.pth"  # e.g., "./pretrained_ckpt/swin_tiny_patch4_window7_224.pth"

# --- Train ---
OUTPUT_DIR = "./runs/minimal"
LR = 1e-3
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 4
EPOCHS = 100
NUM_WORKERS = 0
DEVICE = "cuda"  # "cuda" or "cpu"
