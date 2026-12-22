import sys, traceback
VJ = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa"
sys.path.insert(0, VJ)
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, ModalityConfig

DATA = "/scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/lerobot/local/spurdiag_oracle_no_noops_1.0.0_lerobot"
video_keys = ["video.primary_image", "video.wrist_image"]
state_keys = ["state.x", "state.y", "state.z", "state.roll", "state.pitch", "state.yaw", "state.pad", "state.gripper"]
action_keys = ["action.x", "action.y", "action.z", "action.roll", "action.pitch", "action.yaw", "action.gripper"]
lang_keys = ["annotation.human.action.task_description"]
mc = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=video_keys),
    "state": ModalityConfig(delta_indices=[0], modality_keys=state_keys),
    "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=action_keys),
    "language": ModalityConfig(delta_indices=[0], modality_keys=lang_keys),
}
try:
    ds = LeRobotSingleDataset(DATA, mc, "new_embodiment", video_backend="opencv", transforms=None)
    print("dataset len:", len(ds))
    x = ds[0]
    for k, v in x.items():
        print("  ", k, "shape=", getattr(v, "shape", None), "type=", type(v).__name__)
    print("FULL READ OK (opencv backend, video-backed)")
except Exception as e:
    traceback.print_exc()
    print("FAILED:", repr(e)[:400])
