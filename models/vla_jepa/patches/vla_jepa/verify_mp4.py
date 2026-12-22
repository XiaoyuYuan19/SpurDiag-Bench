import sys, numpy as np
VJ = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa"
sys.path.insert(0, VJ)
from starVLA.dataloader.gr00t_lerobot.datasets import get_frames_by_timestamps

DST = "/scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/lerobot/local/spurdiag_oracle_no_noops_1.0.0_lerobot"
p = DST + "/videos/chunk-000/image/episode_000000.mp4"
ts = np.array([0.0, 0.1, 0.5, 1.0, 1.7])
for backend in ["torchvision_av", "opencv"]:
    try:
        fr = get_frames_by_timestamps(p, ts, video_backend=backend)
        print("backend", backend, "-> frames", fr.shape, fr.dtype, "min/max", fr.min(), fr.max())
        print("DECODE OK with", backend)
        break
    except Exception as e:
        import traceback; traceback.print_exc()
        print("backend", backend, "FAILED:", repr(e)[:200])
