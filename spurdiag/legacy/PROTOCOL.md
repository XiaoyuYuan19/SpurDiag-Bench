# exp47 复现口径（issue #9）

两个 eval，口径在这里定死，五个模型一字不改地照做。

## A. 官方 LIBERO-Object 复现

- **套件**：`libero_object`，10 task × **50 episode** = **500 rollout**。
- **判据**：用各模型**官方 harness 自带**的 `done`/success，不换成我们的 `_in_box`。
  这一步是 fidelity gate，目的是证明我们的推理链路忠实，所以必须用它们自己的尺子。
- **初始状态**：官方 `init_states`，不用我们的 180 init。
- **权重**：released LIBERO-Object checkpoint，**零额外微调**。
- **通过线**：与论文报告数差 ≤ 2 个百分点。差更多就先修管线，不许带着往下走。
- **输出**：`results/<model>/official/summary.json`，字段
  `{model, ckpt, n_episodes, n_success, SR, per_task: {task: [k, n]}, harness, commit}`。

## B. SpurDiag-Bench 180×6

- **场景**：`data/` 里已有的 **180 个 bddl** × **6 个被指令的目标** = **1080 rollout**。
  每对一个 init（默认第一个）。
- **判据**：`_in_box` —— 物体**末态**在筐 site 盒内。报 `final_in`，不是 `ever_in`。
- **MAX_STEPS = 400**。
- **图像**：eval 内 `get_libero_image` 做 `[::-1,::-1]` 转 180°。**必须翻**，no-flip 是坏实验。
- **只报 plain SR**，不拆 cond / home（180 个槽位天然均匀，home-bias 地板 ≈ 1/6）。
- **UNNORM key**：base 档一律 `libero_object_no_noops`（这是 released ckpt 的训练统计量）。
- **输出**：每个 bddl 一个 json，字段 `scene/target/init/final_in/ever_in/steps/target_in_prior_slot`，
  汇总进 `results/<model>/sr180/summary.json`。

## C. 作业纪律

- **登录节点只许跑纯 numpy/sklearn 的统计**，任何模型前向必须 sbatch 上 GPU 节点。
- 账户优先级：`project_2019711` → `project_2011211` → `project_2015603`。
  单账户 40 GPU 上限，跨账户铺开。
- 分片高并发：官方 500 条按 task array 0-9；180×6 按 10 场景一片 array 0-17。
- **开 GPU 作业前先报一声预估花销。**
- ARM venv 只在 Roihu 节点跑；`small` 分区是 x86，aarch64 venv 会 `Exec format error`。
- `MUJOCO_GL=egl`（ARM 无 osmesa）。

## D. 目录

```
experiments/47_fig1a_repro/
  PROTOCOL.md  SCOUT.md  RESULTS.md
  common/      # bddl 列表、SR 统计、汇总脚本
  oft/ rynnvla/ dreamvla/ flower/ spatialforcing/
  results/<model>/{official,sr180}/
```

不改 `23_dreamvla` / `38_openvla_oft_official_basket` / `39_rynnvla_official_basket` 里的任何文件；
要复用就 import 或 symlink，新脚本一律落在 47 下面。

git 只加脚本和这三个 md，**不加**权重 / rollout json 之外的大件 / 视频 / npz。
