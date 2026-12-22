import sys, torch, torch.nn as nn
sys.path.insert(0, "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla")
from prismatic.models.policy.transformer_utils import MAPBlock


class ActionDecoder(torch.nn.Module):
    def __init__(self, window_size=12, hidden_dim=512):
        super().__init__()
        self.latent_action_pool = MAPBlock(n_latents=1, vis_dim=4096, embed_dim=hidden_dim, n_heads=hidden_dim // 64)
        self.visual_pool = MAPBlock(n_latents=1, vis_dim=4096, embed_dim=hidden_dim, n_heads=hidden_dim // 64)
        self.proj = nn.Sequential(nn.Linear(hidden_dim, 7 * window_size), nn.Tanh())


ad = ActionDecoder(window_size=12)
off = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla/checkpoints/univla-7b-224-sft-libero/univla-libero-object/action_decoder.pt"
sd = torch.load(off, map_location="cpu")
missing, unexpected = ad.load_state_dict(sd, strict=False)
print("missing keys:", list(missing))
print("unexpected keys:", list(unexpected))
ad.load_state_dict(sd, strict=True)
print("STRICT LOAD OK -> official action_decoder.pt maps directly onto finetune ActionDecoder")
