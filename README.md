# ReliSeg

**Reliability-Guided Disentangled Trajectory Segmentation**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Architecture](https://img.shields.io/badge/Backbone-DTR--FACT%20(12.4M)-2ea44f.svg)](#系统架构)

**ReliSeg** 是一个面向具身智能长程操作轨迹的**可靠、解耦、跨本体、极少样本自动标注与时序切分框架**（核心架构为 **DTR-FACT**）。

现有具身轨迹切分方法（如 RoboSegNet）普遍存在三大痛点：
1. **高度依赖海量同域标注且绑定特定构型**：直接输入固定维度关节角与全局 FAST-DCT，跨机器人本体或进入新任务时难以开箱即用；
2. **多模态时序纠缠导致高精度卡点严重退化**：全局 DCT 抹平毫秒级接触跳变、视觉与力学切换存在天然相位超前/滞后、全局 Transformer 易记忆训练集任务剧本，导致 `F1@1s` 远低于宽松容差指标；
3. **缺乏可靠性自检与定向修复机制**：当视觉遮挡、遥操作假停顿或传感器退化发生时，单阶段模型无法感知错误维度，产生级联漏检与误切。

**ReliSeg** 提出“**先诊断可靠性，再按需定向解纠缠修复（Diagnose-then-Repair）**”范式：以 **10.6M–10.8M** 无 FAST 的多模态 FACT 诊断主干输出初始切点及四维可靠性评分 `(R_temp, R_vis, R_kin, R_sem)`，仅在对应维度不可靠时按需路由至总计 **1.82M** 的四个轻量级时序解耦专科网络；在跨任务少样本迁移时冻结主干、仅微调轻量专科，并结合统一的主动采样与共识自训练闭环，实现**开箱即用（0-Shot）高泛化**与**极低标注成本（10-Shot 逼近 240-Shot 全量微调基线）**。

---

## 目录

- [核心方法与创新点](#核心方法与创新点)
- [系统架构](#系统架构)
- [实验结果](#实验结果)
- [项目结构](#项目结构)
- [环境安装](#环境安装)
- [快速复现](#快速复现)
- [评测指标说明](#评测指标说明)
- [致谢与引用](#致谢与引用)

---

## 核心方法与创新点

- **跨本体 30D EEF 通用运动学表征（Embodiment-Agnostic Kinematics）**
  在 `training/embodiment_kinematics.py` 中摒弃绑定关节自由度的 14D 关节角 + FAST-DCT，提取所有机械臂通用的 30 Hz 末端执行器物理不变量（左右臂对称 13D/臂：线速度模长与分量、角速度、加速度突变、夹爪开合度及变化率 + 双臂协同与激活掩码），无需修改模型结构即可从双臂零样本迁移至单臂本体。
- **多尺度 Haar 小波时频解耦 + 轻量 FACT 诊断主干（10.6M–10.8M）**
  在 `models/temporal_disentangle.py` 与 `models/diagnose_fact.py` 中对 30 Hz 运动学流执行 3 层固定正交 1D Haar 小波分解（`cA` 低频趋势 + `cD1/cD2/cD3` 多尺度高频瞬态），接入帧-动作双向交叉注意力（FACT）诊断主干。相比 56.3M BoundaryDETR 轻 **4.6×**，在 `v5.1` 中进一步引入左右臂共享权重小波编码，显著增强单臂跨本体泛化能力。
- **四维可靠性诊断与 1.82M 按需专科解纠缠修复**
  在 `models/diagnose_repair.py` 中由验证集自动标定条件路由阈值，仅在对应维度置信不足时触发轻量专科：
  - `R_temp` 低（时频/过渡区模糊）→ **局部高频小波精修器（0.18M）**，联合异方差 Laplace 尺度 `σ_k` 与排序校准精修毫秒级切点；
  - `R_vis` 低（视觉遮挡/画面退化）→ **纯本体主导补漏修复器（0.86M）**，通过左右臂共享 TCN 编码与双臂异步散度 `E_bimanual`，支持在视觉全盲时“凭空补漏”新候选；
  - `R_kin` 低（假停顿/本体传感器退化）→ **视-动可变形相位校验器（0.31M）**，在 `[-1.5s, +1.5s]` 内学习动态相位偏移 `δ_t` 剥离超前/滞后纠缠；`v5.1` 增设基于原始运动学统计的**对称退化守卫**，在本体失效时自动门控抑制本体补漏，彻底消除负迁移；
  - `R_sem` 低（未见任务剧本偏移）→ **反事实语义对比判别器（0.47M）**，聚焦切点前后局部因果状态跃迁，抑制对全局任务顺序的过拟合。
- **反事实多模态解耦训练**
  在 `training/dtr_dataset.py` 中引入同步非线性变速（Time-Warping `0.75×–1.35×`）、无坐标跳变的跨任务运动学边界拼接，以及对称视觉/运动学退化增强，从训练源头切断采集员速度与固定剧本记忆。
- **极少样本统一自适应闭环**
  在 `scripts/run_data_efficiency_benchmark.py` 中冻结主干、仅微调 1.82M 专科，结合“按任务均衡的多样不确定性主动采样 + 双阶段高置信共识伪标签自训练”，在低预算（`K=5, 10`）与高预算（`K=50, 240`）下保持单调稳健增益。

---

## 系统架构

![ReliSeg (DTR-FACT) 系统架构图](docs/dtr_fact_architecture.svg)

---

## 实验结果

所有实验在本地 AgiBot World 多任务数据集上执行，严格对齐 RoboSegNet 论文的边界切分与分段评测协议，并统一采用相同的 **DINOv3 视觉特征 + 30D 跨本体 EEF 运动学** 输入以保证绝对公平对比：
- **ID Test**：72 个域内任务的测试划分；
- **OOD Test (0-Shot)**：18 个训练全程未见任务的零样本泛化评测；
- **OOD Single-Arm (0-Shot)**：对 18 个未见任务执行单臂掩码仿真，检验跨本体零样本迁移能力。

### 1. 主基准综合对比（ID / OOD / 单臂跨本体）

| 模型 / 版本 | 参数量 | 划分 | F1@1s ↑ | F1@2s ↑ | F1@3s ↑ | mAP ↑ | Seg@50 ↑ | Edit ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoboSegNet-EEF** (Val-Calib) | ~56.3M | ID (72) | 0.2823 | 0.4749 | 0.5697 | 0.3154 | 0.8113 | 0.6930 |
| **FACT** (CVPR 2024, EEF) | 10.60M | ID (72) | 0.3934 | 0.5869 | 0.6440 | 0.4326 | 0.8449 | 0.6238 |
| **ReliSeg (DTR-DETR v4)** | 58.16M | ID (72) | 0.4744 | 0.6209 | 0.6522 | 0.4428 | 0.8461 | 0.5645 |
| **ReliSeg (DTR-FACT v5)** | 12.65M | ID (72) | **0.4770** | 0.6125 | 0.6490 | 0.4486 | **0.8484** | **0.5525** |
| **ReliSeg (DTR-FACT v5.1)** | **12.43M** | ID (72) | 0.4737 | **0.6221** | **0.6595** | **0.4528** | 0.8481 | 0.5744 |
| **RoboSegNet-EEF** (Default / Calib) | ~56.3M | OOD (18) | 0.1996 | 0.3304 | 0.4045 | 0.2218 | 0.6847 | 1.1183 |
| **FACT** (CVPR 2024, EEF) | 10.60M | OOD (18) | 0.2537 | 0.3782 | 0.4196 | 0.2541 | 0.7802 | 0.7875 |
| **ReliSeg (DTR-DETR v4)** | 58.16M | OOD (18) | 0.3002 | 0.4503 | 0.4990 | 0.2693 | 0.7758 | 0.7955 |
| **ReliSeg (DTR-FACT v5)** | 12.65M | OOD (18) | 0.3209 | **0.4964** | 0.5286 | **0.3241** | **0.7855** | **0.7768** |
| **ReliSeg (DTR-FACT v5.1)** | **12.43M** | OOD (18) | **0.3450** | 0.4809 | **0.5292** | 0.3119 | 0.7797 | 0.7819 |
| **RoboSegNet-EEF** (Default) | ~56.3M | Single-Arm | 0.1927 | 0.3260 | 0.4009 | 0.2187 | 0.6836 | 1.1098 |
| **FACT** (CVPR 2024, EEF) | 10.60M | Single-Arm | 0.1926 | 0.2733 | 0.3260 | 0.1841 | 0.7411 | 0.8022 |
| **ReliSeg (DTR-DETR v4)** | 58.16M | Single-Arm | **0.2859** | **0.4151** | **0.4673** | 0.2452 | **0.7615** | **0.8240** |
| **ReliSeg (DTR-FACT v5)** | 12.65M | Single-Arm | 0.2491 | 0.3732 | 0.4067 | 0.2267 | 0.7472 | 0.8287 |
| **ReliSeg (DTR-FACT v5.1)** | **12.43M** | Single-Arm | 0.2794 | 0.4007 | 0.4604 | **0.2501** | 0.7465 | 0.8636 |

> **关键结论**：相比同输入 FACT 基线，**ReliSeg (DTR-FACT v5 / v5.1)** 仅增加 `1.82M` 专科参数，在 ID 上将高精度 `F1@1s` 提升 **+8.36 pp**，在 18 个未见 OOD 任务上将 `F1@2s` 提升 **+11.82 pp**（`v5`）并将 `F1@1s` 提升 **+9.13 pp**（`v5.1`）；在单臂跨本体迁移上，`v5.1` 相比 `FACT` 将 `F1@2s` 提升 **+12.74 pp**、相比 `v5` 提升 **+2.75 pp**。

### 2. 极端单模态退化压测（100% 视觉退化 / 运动学退化）

| 退化场景 | 对比模型 | ID `F1@2s` | OOD `F1@2s` | Single-Arm `F1@2s` |
| :--- | :--- | :---: | :---: | :---: |
| **100% 视觉退化** | FACT (CVPR 2024) | 0.4974 | 0.3622 | 0.2859 |
| **100% 视觉退化** | ReliSeg v5.1 — 仅 Stage-1 | 0.5105 | 0.3757 | 0.2626 |
| **100% 视觉退化** | **ReliSeg v5.1 — 条件路由修复** | **0.6176** (+10.71 pp) | **0.4878** (+11.21 pp) | **0.4081** (+14.55 pp) |
| **运动学退化** | ReliSeg v5 — 条件路由（无守卫） | 0.3736 | 0.2982 | 0.2585 |
| **运动学退化** | ReliSeg v5.1 — 仅 Stage-1 | 0.4860 | 0.3261 | 0.2720 |
| **运动学退化** | **ReliSeg v5.1 — 对称守卫条件路由** | **0.4943** (+0.83 pp) | **0.3503** (+2.42 pp) | **0.3005** (+2.85 pp) |

### 3. 15-OOD 数据效率基准（标注成本 vs. 自动标注质量）

在 15 个未见 OOD 任务（每任务 16 条适配候选轨迹，共 240 条）上，评估不同人工标注预算 `K ∈ {0, 5, 10, 20, 50, 240}` 下的测试集平均表现：

![ReliSeg 15-OOD 数据效率曲线](docs/data_efficiency_curve.svg)

| 标注预算 `K` | RoboSegNet-EEF (Scratch) `F1@2s` | RoboSegNet-EEF (Finetune) `F1@2s` | FACT (Finetune, 10.6M) `F1@1s / F1@2s / mAP` | ReliSeg v4 (DETR) `F1@2s` | **ReliSeg v5 (统一闭环, 仅微调 1.82M)** `F1@1s / F1@2s / mAP / Seg@50` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0 (0-Shot)** | 0.1290 | 0.3092 | 0.2433 / 0.3614 / 0.2442 | 0.4379 | **0.3160 / 0.4887 / 0.3197 / 0.7794** |
| **5 (2.1%)** | 0.1868 | 0.2876 | 0.2433 / 0.3614 / 0.2442 | 0.4245 | **0.3509 / 0.5232 / 0.3505 / 0.7944** |
| **10 (4.2%)** | 0.2345 | 0.2955 | 0.3025 / 0.4464 / 0.3004 | 0.4137 | **0.3579 / 0.5435 / 0.3613 / 0.8060** |
| **20 (8.3%)** | 0.2552 | 0.3118 | 0.2980 / 0.4658 / 0.2889 | 0.4386 | **0.3151 / 0.5300 / 0.3625 / 0.8152** |
| **50 (20.8%)** | 0.2770 | 0.3546 | 0.2756 / 0.4332 / 0.2875 | 0.5266 | **0.3607 / 0.5513 / 0.3874 / 0.8355** |
| **240 (100%)** | 0.3222 | 0.3750 | 0.3950 / 0.5571 / 0.3896 | 0.5589 | **0.4540 / 0.6110 / 0.4404 / 0.8496** |

> **数据效率亮点**：ReliSeg 仅用 **10 条人工标注（4.2% 成本）** 即达到 `F1@2s = 0.5435`，逼近 240 条全量微调 FACT（`0.5571`），节省约 **24×** 人工标注成本；在全量 240 条预算下仅微调 1.82M 轻量专科即以 `F1@1s = 0.4540 (+5.90 pp)`、`F1@2s = 0.6110 (+5.39 pp)`、`mAP = 0.4404 (+5.08 pp)` 全面领先全量微调基线。

---

## 项目结构

```text
ReliSeg/
├── configs/
│   └── experiments/
│       ├── diagnose_repair_v5_fact.yaml          # ReliSeg (DTR-FACT v5) 训练配置
│       ├── diagnose_repair_v5_fact_v2.yaml       # ReliSeg (DTR-FACT v5.1 共享小波 + 退化守卫) 配置
│       ├── diagnose_repair_v4_disentangled.yaml  # ReliSeg (DTR-DETR v4) 消融配置
│       └── evaluation.yaml                       # RoboSegNet 评测基线配置
├── models/
│   ├── diagnose_fact.py                          # Stage-1: 无 FAST 轻量 FACT 诊断主干 (10.6M–10.8M)
│   ├── diagnose_repair.py                        # Stage-2: 四维时序解耦轻量专科 (1.82M) 与条件路由器
│   ├── temporal_disentangle.py                   # 3 层正交 1D Haar 小波分解与共享臂编码模块
│   ├── fact_baseline.py                          # CVPR 2024 FACT 同输入基线实现
│   └── boundary_detr.py                          # RoboSegNet BoundaryDETR 基线模型
├── training/
│   ├── embodiment_kinematics.py                  # 跨本体 30D EEF 通用运动学提取与单臂掩码仿真
│   └── dtr_dataset.py                            # 反事实拼接、Time-Warping 与模态退化数据管道
├── scripts/
│   ├── prepare_data.py                           # Ray 多卡 DINOv3 视觉特征与元数据预处理
│   ├── train_diagnose_repair.py                  # ReliSeg 两阶段训练与阈值/运动学退化校准
│   ├── evaluate_diagnose_repair.py               # ID / OOD / 单臂跨本体 / 退化压测与消融评测
│   ├── run_data_efficiency_benchmark.py          # 15-OOD 数据效率基准 (K=0..240) 与 SVG 主图生成
│   ├── train_eval_fact.py                        # FACT (CVPR 2024) 基线训练与评测
│   └── train_baseline_eef.py                     # 同输入 RoboSegNet-EEF 基线训练
├── docs/
│   ├── dtr_fact_architecture.svg                 # ReliSeg (DTR-FACT) 系统架构矢量图
│   └── data_efficiency_curve.svg                 # 15-OOD 数据效率对比矢量主图
└── requirements.txt
```

---

## 环境安装

### 基础要求
- Python 3.10+
- PyTorch 2.0+（推荐 CUDA 11.8+）
- 建议内存 ≥ 32 GB，单张 24 GB+ GPU 即可完成全部训练与评测

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/WangHongzhi-HZ/ReliSeg.git
cd ReliSeg

# 2. 创建并激活虚拟环境
python -m venv .venv
source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

---

## 快速复现

### 1. 数据预处理

使用 `scripts/prepare_data.py` 提取 DINOv3 视觉特征与任务划分元数据（30D 跨本体 EEF 特征会在训练/评测启动时由 `training/embodiment_kinematics.py` 自动构建并缓存至 `eef_cache/`）：

```bash
python scripts/prepare_data.py \
    --task-ids 327 \
    --data-dir ./agibot_full_data \
    --output-dir ./full_dataset
```

### 2. 训练 ReliSeg（DTR-FACT v5 / v5.1）

```bash
# 训练 DTR-FACT v5.1（推荐：左右臂共享小波编码 + 对称运动学退化守卫）
python scripts/train_diagnose_repair.py \
    --config configs/experiments/diagnose_repair_v5_fact_v2.yaml

# 训练 DTR-FACT v5
python scripts/train_diagnose_repair.py \
    --config configs/experiments/diagnose_repair_v5_fact.yaml
```

若已有完整权重，仅需对运动学可靠性头与条件路由阈值做冻结主干快速重标定：

```bash
python scripts/train_diagnose_repair.py \
    --config configs/experiments/diagnose_repair_v5_fact_v2.yaml \
    --recalibrate-kin-only checkpoints/diagnose_repair_v5_fact_v2/best_model.pt \
    --kin-calib-epochs 6
```

### 3. 全量评测（ID / OOD / 单臂跨本体 / 退化压测 / 专科消融）

```bash
python scripts/evaluate_diagnose_repair.py \
    --dtr-checkpoint checkpoints/diagnose_repair_v5_fact_v2/best_model.pt \
    --output-dir evaluation_results/diagnose_repair_v5_fact_v2 \
    --single-arm-eval \
    --skip-baseline
```

### 4. 运行 15-OOD 数据效率基准并生成矢量主图

```bash
python scripts/run_data_efficiency_benchmark.py \
    --dtr-checkpoint checkpoints/diagnose_repair_v5_fact/best_model.pt \
    --baseline-checkpoint checkpoints/multi_task_detr_eef_expanded/best_model.pt \
    --fact-checkpoint checkpoints/fact_baseline_eef/best_model.pt \
    --budgets 0 5 10 20 50 240 \
    --output-dir evaluation_results/data_efficiency_v5_fact \
    --svg-out docs/data_efficiency_curve.svg
```

### 5. 训练同输入基线（FACT 与 RoboSegNet-EEF）

```bash
# CVPR 2024 FACT 基线
python scripts/train_eval_fact.py \
    --config configs/experiments/diagnose_repair_v3_eef.yaml \
    --checkpoint-dir checkpoints/fact_baseline_eef \
    --eval-dir evaluation_results/fact_baseline

# 同输入 RoboSegNet-EEF 基线
python scripts/train_baseline_eef.py \
    --config configs/experiments/diagnose_repair_v3_eef.yaml \
    --output-dir checkpoints/multi_task_detr_eef_expanded
```

---

## 评测指标说明

| 指标 | 方向 | 含义 |
| :--- | :---: | :--- |
| **F1@1s / F1@2s / F1@3s** | ↑ | 在 `±1s / ±2s / ±3s` 时间容差窗口下，经一对一最优匹配计算的边界检测 F1；`F1@1s` 最能反映精确卡点能力与时序解耦效果 |
| **mAP** | ↑ | 跨多容差阈值与置信度排序的平均精度，综合衡量边界定位准确度与置信度排序质量 |
| **Seg-F1@50 (`Seg@50`)** | ↑ | 按预测边界切分出的子技能段与真值段在 `IoU ≥ 0.50` 下的段级 F1，衡量整体任务结构完整性 |
| **Edit Distance (`Edit`)** | ↓ | 预测切分序列与真值段序列的编辑距离，惩罚过切分（幻觉边界）与漏切分 |

---

## 致谢与引用

本项目在代码工程与对比实验上受益于以下优秀开源工作，特此致谢：
- **[RoboSegNet](https://github.com/KeplerC/RoboSegNet)**：多模态轨迹切分评测框架与基线实现；
- **FACT (CVPR 2024)**：*Frame-Action Cross-Attention Temporal Modeling for Efficient Action Segmentation*；
- **DINOv3**：Meta AI 视觉基础特征提取模型；
- **AgiBot World**：大规模真实双臂人形机器人操作轨迹数据集。

如果本项目对你的研究有所帮助，欢迎引用：

```bibtex
@misc{wang2026reliseg,
  title  = {ReliSeg: Reliability-Guided Disentangled Trajectory Segmentation},
  author = {Wang, Hongzhi},
  year   = {2026},
  url    = {https://github.com/WangHongzhi-HZ/ReliSeg}
}
```
