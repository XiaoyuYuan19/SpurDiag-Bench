# 主线追踪 — 放筐数据重采
> compact 后先读这个，再读 `FINDINGS_mimicgen.md` 的第一节。
> 最后更新 2026-09-04 收工。

## 目标（一句话）
重采放筐 demo，消掉 proprio 捷径，让 benchmark 的 SR 真正反映 V-L 绑定而不是被捷径污染。

## 状态：数据侧全部完成，卡在"要不要重训、重训哪些"

- [x] A1 装 mimicgen+robomimic 独立 venv（`backbone/mimicgen_env/.venv`）—— 装了但**最后没用上**
- [x] A2 手搓变换够用，跳过官方 `EnvInterface` 移植
- [x] A3 配方定稿：`LEADMODE=interp JITTER=0.03 ANOISE=0.02 TELEPORT=1 NSRC=3`
- [x] A4 生成 3240 次尝试 → 2589 成功 → 过滤"没松手" → **2541 条**
- [x] A4b 补渲（★必须 `force_update=True`，见下）
- [x] A4c 转换：LeRobot `*_v2` 三种切分 + TFDS `1.2.0` @ `datasets/tfds_v2`
- [x] A5 验收：四缺陷修三条，每项追平/超过官方；图像有效性已验
- [ ] **A6 重训 ← 唯一待用户拍板**：A=JEPA+UniVLA 6.3k BU / B=全7模型 ~13k / C=只UniVLA 1.7k
- [x] B1 3.5cm 之谜 = 我 POC 的 bug，数据没问题
- [x] B2 AAAI 引文缺口：四篇全没引，bibtex 拟稿在 FINDINGS 第 5 节

## 数据集位置

```
data/demos_basket_v2/                                   2541 条 / 89G   源 ep_*.npz
datasets/lerobot/local/spurdiag_oracledemos_basket_holeout_v2   1928 / 52G  ← 训练用
datasets/lerobot/local/spurdiag_oracledemos_basket_v2           2088 / 56G
datasets/lerobot/local/spurdiag_oracledemos_basket_inhole_v2     160 / 4.3G
datasets/tfds_v2/spurdiag_basket_no_noops/1.2.0                 1928 / 16G  ← 独立目录!
experiments/22_1_basket_fix/vid_v2/                     6 条示例 mp4
experiments/22_1_basket_fix/gen_final/, gen_topup/      生成中间产物(含 simstate,可重渲)
```

## 重训入口（都已就绪）

```
UniVLA  experiments/33_univla_official_basket/run_basket_v2.sh      直接跑
        FREEZE_AD=True 是 frzact 臂; DATA_ROOT 默认 datasets/tfds_v2
JEPA    experiments/30_official_basket/config/basket_{oracle,frzact}_v2.yaml
        ★需先跑 experiments/22_1_basket_fix/run_video_v2.sh (图像LeRobot->视频LeRobot)
```

## ⚠️ 四条会误导后续分析的更正

1. 官方线性 R² 是 **0.424** 不是 0.346；官方槽位@1-3 是 **0.301** 不是 −0.160
2. RBF R² 随样本量剧变（120条−0.544 / 400条0.641 / 1556条0.753），**论文报线性 R²**
3. "对齐官方 R²"是错误目标：官方目标只在 2 个固定位置、3/6 物体零抖动，没东西可解码。正确判据=早期窗口可解码性
4. 第四条缺陷（零重试/零恢复）只 0%→3%（官方 11%），**没根治**，别说成四条全修好

## ★ 踩过的坑（别再踩）

| 坑 | 症状 | 解 |
|---|---|---|
| **robosuite 观测缓存** | 直接设 sim state 后读 `_get_observations()` 拿到建环境时那张图，**整批渲染每帧相同**（LeRobot 只有 324M 而非 52G 才暴露） | `force_update=True`；**验证必须查帧间变化**，比均值方差区分不出来 |
| 在 eval 场景上生成 | 评测污染 | `TELEPORT=1` 复刻老采集器的随机布局瞬移 |
| 源/目标读取时机不一致 | 物体 z 是名义值，第一步物理后才落到真实高度，混用导致轨迹抬高 3.5cm | 两边都走 `SETTLE=10` |
| uv 的 editable libero | `MAPPING={}` 空 | 手写 `zz_libero_src.pth` |
| 登录节点没 GL | osmesa 崩 | 生成阶段 `MUJOCO_GL=disable` + 不建渲染器 |
| EGL 分卡 | mujoco 要"可见集合内下标"(恒0)、robosuite 要"是 CUDA_VISIBLE_DEVICES 子串"，互相打架，3/4 分片静默崩 | 不覆盖 `CUDA_VISIBLE_DEVICES`，`EGL_DEVICE_ID=0`，32 分片共用一张卡 |
| 作业跑着时动数据目录 | TFDS 构建 FileNotFoundError | 动之前先 `squeue` |
| sbatch 提交即复制脚本 | 改文件不影响已提交作业 | 改完必须重新 sbatch |
| TFDS 取"最新版本" | 建 1.2.0 会让跑 1.1.0 的脚本悄悄换数据 | 建到独立目录 |

## 硬约束

- 不碰 `backbone/univla/.venv`（7 个模型全靠它）
- 不碰 pi0 / Rynn(exp39) / DreamVLA 的目录和 git
- 不 scancel 别人的 job
- 生成阶段不渲染 → 无 GL，登录节点即可；渲染才要 GPU（28 秒/条）
- 账号：project_2019711(主) / project_2011211 / project_2015603
- 用户偏好：别堵 CPU 分区（small/medium 常满），GPU 分区空

## 花销
整个重采战役约 300 BU（含两次返工）。对比一次 JEPA 训练 2304 BU。
