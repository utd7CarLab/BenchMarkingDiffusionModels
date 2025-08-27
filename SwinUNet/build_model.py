# build_model.py
# Minimal Swin-UNet builder that loads pretrained weights.
import torch
from SwinUnet.config import get_config
from SwinUnet.networks.vision_transformer import SwinUnet as ViT_seg

def _maybe_get_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "net", "module", "ema_state_dict"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    return ckpt

def _strip_ddp_prefix(sd):
    return { (k[7:] if k.startswith("module.") else k): v for k, v in sd.items() }

def safe_load_full(model, path):
    ckpt = torch.load(path, map_location="cpu")
    sd = _strip_ddp_prefix(_maybe_get_state_dict(ckpt))
    msd = model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
    ret = model.load_state_dict(filtered, strict=False)
    # print("missing:", len(ret.missing_keys), ret.missing_keys[:10])
    # print("unexpected:", len(ret.unexpected_keys), ret.unexpected_keys[:10])

    # # keys that actually loaded = the ones you put in `filtered`
    # print("loaded (shape-matched):", len(filtered))
    return model

def build_swinunet(cfg_path, num_classes, img_size, pretrained_full_ckpt=None, pretrained_encoder_ckpt=None, device="cuda"):
    # Tiny args shim for get_config
    class _A:
        def __init__(self, p): 
            self.cfg = p; self.batch_size = 1
            self.zip=False; self.cache_mode="part"; self.resume=None
            self.accumulation_steps=0; self.use_checkpoint=False
            self.amp_opt_level="O1"; self.tag=""; self.eval=False
            self.throughput=False; self.opts=None
    cfg = get_config(_A(cfg_path))

    if pretrained_encoder_ckpt:
        cfg.defrost(); cfg.MODEL.PRETRAIN_CKPT = pretrained_encoder_ckpt; cfg.freeze()

    model = ViT_seg(cfg, img_size=img_size, num_classes=num_classes).to(device)

    # if pretrained_full_ckpt:
    #     print('safe load from full ckpt', pretrained_full_ckpt)
    #     model = safe_load_full(model, pretrained_full_ckpt)
    # else:
    #     print('load from encoder ckpt')
    #     model.load_from(cfg)  # load encoder (Swin) weights
    return model
