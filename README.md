# VRF-Qwen2.0

基于 **视觉共振场（Visual Resonance Field, VRF）** 的多模态大模型视觉重采样实验项目。

将 Qwen2-VL 视觉编码器输出的 ViT 特征图视为一个连续场，通过**可逆常微分方程（ODE）**演化到稳态，再池化为固定数量的视觉 token 送入语言模型。可逆性由逆向演化重构初始场的损失来约束，使压缩后的 token 尽量保留原始视觉信息。
---

## 设计思想：视觉共振场（Visual Resonance Field）

> 本节是 VRF 的动机介绍与设计哲学，论述愿景层假设；当前代码的实现现状见「方法」与「当前状态」。两者不一致之处以「当前状态」为准。

### 一句话

视觉理解不是一条串行的 token 推理链，而是**一个连续场在图像力作用下的演化与共振**，场的稳态即理解；由此得到的场作为结构化输入驱动下游任务，语言只是事后的注释，而非推理介质。

### 三条灵感

| 来源 | 借用的观点 | 对应到 VRF |
|---|---|---|
| **场论** | 粒子是场的激发，而非孤立存在 | 视觉表征以覆盖整个空间的连续场 φ(x,t) 存在，而非若干离散 slot |
| **格式塔心理学** | 整体意义先于局部细节涌现 | 场内的自相互作用让全局结构从局部特征中“完形”出来 |
| **可逆热力学** | 理想热机通过可逆循环逼近卡诺效率 | 演化过程设计为可逆，使信息耗散尽可能小 |

### 与当前实现的对应

| 设计草图 | 公式 / 概念 | 代码现状 |
|---|---|---|
| 视觉编码器 | ViT 特征 F ∈ ℝ^{H×W×D} | Qwen2-VL 冻结视觉塔输出 F |
| 共振场初始化 | 连续场 φ(x,0) | `field_proj(F)` 投影为 16×16×256 的场 |
| 扩散项 | α∇²φ 空间平滑 | 卷积平滑模块（`diffusion_weight`） |
| 图像力 | β(F_proj − φ) 对齐 | cross-attention，场作 query、F 作 key/value |
| 自相互作用 | γ·NonLin(φ) 非线性共振 | 两层 MLP（`mlp_weight`） |
| 演化到稳态 | 神经 ODE 求解 | 5 步前向欧拉（`ode_steps`、`dt`） |
| 解码 | 池化后送下游 | `adaptive_avg_pool2d` → 64 个视觉 token → LLM |
| 训练目标 | 能量基对比学习（EBM） | 暂未采用，现为 lm_loss + 可逆性损失 |
| 可逆性约束 | φ_T 逆向演化重构初始场 | `rev_loss = MSE(φ_0_recon, φ_0)`（逆向为负步长显式欧拉） |

### 为什么说它可能更“省熵”

- **串行 token 是强不可逆过程**：每生成一个 token 都丢掉大量信息；连续场的演化可以做到（近似）可逆，信息损失更可控。
- **离散符号是瓶颈**：把连续视觉压成离散 token 类似蒸汽冷凝，必然损失潜热；场没有这次“翻译”。
- **因果链 vs 整体共振**：token 是 A→B→C 的牛顿式链条，场是各部分同时相互影响的整体动力学，理解是涌现而非推导。

### 与相关工作的定位

- **DeepLatent**：并行的 2D 潜在图，但静态、一次生成，没有时间演化；VRF 强调“理解是一个过程”。
- **Uni-LaDiR**：用扩散做推理，但每步随机、无方向；VRF 的演化是确定性 PDE。
- **ReaLVR**：要求 token 对齐视觉证据，但 token 仍是离散瓶颈；VRF 用连续场绕开瓶颈。
- **LUT**：用归因惩罚事后筛选有用的 token；VRF 试图让“有用”成为动力学本身的性质。

### 待验证的假设（坦诚部分）

VRF 并没有消除难题，只是换了一组：

1. PDE 的具体形式如何确定？现有三项都可由标准注意力/卷积模块替代，写成 PDE 本身不构成新的归纳偏置。
2. 如何保证稳态对应“正确理解”？场可能收敛到与图像无关的退化不动点。
3. 可逆目标能否约束动力学？φ_0 是 F 的确定性函数，逆向路径又同时拿到 F，rev_loss 可被“让场不动”或“逆向直接抄 F”这类退化解满足。
4. 可逆性与下游判别性在瓶颈下是竞争关系：均匀保真未必利于 VQA。

因此这条路线的主张应分层看待：**“场演化 + 高压缩比 + 结构化输入”** 是当前可验证的部分；**“可逆即更好”** 仍待消融实验（`lambda_rev = 0 / 0.1 / 0.5`、VRF vs mean-pool-64、token 数 64→128→256）与下游指标（VQA 准确率）支持。

---

## 方法

```
图像 ──Qwen2-VL Processor──> pixel_values [N_patch, 1176] + grid_thw [t,h,w]
                     │
                     ▼
          Qwen2-VL ViT(冻结) ──> F [B, N_tok, D]
                     │
                     ▼
        field_proj + reshape:  F → φ₀  [B,H,W,C]        （初始场）
                     │
                     ▼
   dφ/dt = CrossAttn(φ, F) + w_d·Diffusion(φ) + w_m·MLP(φ)
                     │  × ode_steps（前向欧拉，dt）
                     ▼
                  φ_T  [B,H,W,C]               （稳态场）
                     │
                     ▼
   adaptive_avg_pool2d → (pool_size × pool_size) → token_proj
                     │
                     ▼
           视觉 token [B, pool_size², C] ──token_adapter──> LLM 嵌入空间
                     │
                     ▼
       [视觉 token ‖ 文本 token] ──> Qwen2-VL 语言模型 ──> lm_loss
                     │
                     ▼
       逆向 ODE: φ_T → φ₀_recon，rev_loss = MSE(φ₀_recon, φ₀)
```

- **图像力注入**：`nn.MultiheadAttention`，以场为 query、ViT 特征为 key/value。
- **扩散项**：两层 3×3 卷积 + GroupNorm + SiLU，用于空间平滑。
- **自相互作用**：两层 MLP，模拟非线性共振。
- **可逆性损失**：从 φ_T 反向演化重构 φ₀，`MSE(φ₀_recon, φ₀)`，并换算 PSNR 作为信息保真度指标。
- **总损失**：`loss = lm_loss + lambda_rev * rev_loss`。
- **哈密顿动力学**（`models/vrf/hamiltonian.py`）：辛结构版本的规划实现，目前尚未接入。

训练时**冻结** Qwen2-VL 的视觉塔与语言模型，只训练 VRF 重采样器和 `token_adapter`。

---

## 目录结构

```
vrf_qwen2.0/
├── main.py                  # DeepSpeed 训练入口
├── configs/
│   ├── base.yaml            # 基础超参（VRF + training）
│   ├── train_qwen.yaml      # 实际训练配置（模型 / 数据 / DeepSpeed / 输出）
│   └── ds_zero2.json        # DeepSpeed ZeRO-2 配置
├── models/
│   ├── qwen_adapter.py      # VRFQwen：冻结 Qwen2-VL + VRF + token_adapter
│   └── vrf/
│       ├── dynamics.py      # 场动力学 f(φ, F)
│       ├── ode_solver.py    # 可逆前向欧拉求解器
│       ├── resampler.py     # 特征 → 场 → ODE → token
│       └── hamiltonian.py   # 哈密顿动力学（未接入）
├── trainers/
│   ├── base_trainer.py      # 可逆性损失 & PSNR
│   └── vqa_trainer.py       # 单卡训练循环（当前入口未使用）
├── data/
│   ├── vqa_v2.py            # VQA v2 数据集（Qwen2-VL processor 预处理）
│   └── coco_caption.py      # COCO Caption 数据集
├── utils/
│   ├── utils.py             # load_config（YAML）
│   ├── metric.py            # PSNR / 信息保留率
│   └── visualize.py         # 场能量演化可视化
├── scripts/
│   ├── train.sh             # 4 卡 DeepSpeed 启动脚本
│   └── single_train.sh      # 单卡调试入口
└── run_env.sh               # 激活训练虚拟环境
```

---

## 环境依赖

- Python ≥ 3.10
- PyTorch（CUDA）、transformers（支持 Qwen2-VL，验证于 4.54.0）
- deepspeed（验证于 0.16.7）
- torchvision、PyYAML、tqdm、matplotlib、Pillow
- wandb（可选，用于训练监控）

> 项目目前没有 `requirements.txt`，依赖需自行安装。本机训练环境为 `/root/vrf` 虚拟环境（`source run_env.sh` 激活）。

---

## 数据准备

使用 VQA v2 的标准 COCO 格式：

```
/data/coco/
├── train2014/                     # COCO_train2014_XXXXXXXXXXXX.jpg
└── annotations/
    ├── vqa_train.json             # {"annotations": [{"image_id", "question_id", "multiple_choice_answer"}, ...]}
    └── vqa_questions.json         # {"questions": [{"question_id", "question"}, ...]}
```

路径在 `configs/train_qwen.yaml` 的 `data` 段配置。

图像统一 resize 到 448×448 后交给 Qwen2-VL processor，保证每张图 patch 数一致（32×32=1024），才能正常组 batch。

---

## 配置

`configs/train_qwen.yaml` 主要字段：

| 段 | 字段 | 说明 |
|---|---|---|
| `model` | `qwen_model_name` | 基座模型（默认 2B 便于调试） |
| | `freeze_vision` / `freeze_llm` | 冻结视觉塔 / 语言模型 |
| `vrf` | `hidden_dim` | 场维度 C |
| | `ode_steps` / `dt` | ODE 演化步数与步长 |
| | `diffusion_weight` / `mlp_weight` | 扩散项 / 非线性项权重 |
| | `pool_size` | 池化后空间尺寸（token 数 = pool_size²） |
| | `use_hamiltonian` | 是否使用哈密顿动力学（当前未实现） |
| `data` | `data_root` / `ann_file` / `ques_file` | 数据路径 |
| | `image_size` / `num_workers` | 输入分辨率 / 加载线程 |
| `training` | `lr`、`batch_size`、`grad_accum_steps`、`epochs` | 优化参数 |
| | `lambda_rev` | 可逆性损失权重 |
| | `bf16` / `fp16` | 混合精度 |
| `deepspeed` | `config_path` | DeepSpeed 配置文件 |
| `output` | `output_dir` / `save_every` / `log_every` | 检查点与日志 |

注意 `ds_zero2.json` 中的 batch 参数必须自洽：
`train_batch_size = train_micro_batch_size_per_gpu × gradient_accumulation_steps × world_size`
（单卡调试：4×4×1=16；四卡：4×4×4=64）

---

## 训练

多卡：

```bash
bash scripts/train.sh
```

等价于：

```bash
deepspeed --num_gpus=4 main.py --config configs/train_qwen.yaml
```

单卡调试（含 VS Code `launch.json` 等价配置）：

```bash
bash scripts/single_train.sh
```

检查点由 DeepSpeed 保存到 `output/epoch{N}/`。

---

## 日志与监控（wandb）

训练默认以 **offline** 模式记录（服务器无法直连 wandb 云端）：

```bash
export WANDB_MODE=offline
bash scripts/train.sh
```

记录保存在 `./wandb/offline-run-*` 目录。之后在有网络的环境下上传：

```bash
wandb sync wandb/offline-run-*
```

若服务器可联网，去掉 `WANDB_MODE=offline` 并先执行一次 `wandb login`。

记录内容：每 `log_every` 步的 `loss`、`lm_loss`、`rev_loss`、`psnr`、`lr`，仅在 rank0 上记录。

---

## 当前状态

训练链路已跑通（单卡与 4 卡 ZeRO-2 均可启动），ep0 完整训练过万 step，loss 正常下降。

遗留问题：

- `hamiltonian.py` 未接入，`use_hamiltonian` 开关无实际作用。
- 无验证集划分，只有训练 loss，无法判断过拟合。
- `configs/base.yaml` 未被读取，实际超参全部来自 `train_qwen.yaml`。

## TODO

- [ ] 接入哈密顿动力学
- [ ] 划分验证集，记录 val loss
- [ ] 补齐 `requirements.txt`
- [ ] 在 COCO Caption 上做场演化可视化与可逆性消融
- [ ] 合并 `base.yaml` 与 `train_qwen.yaml` 的配置加载逻辑
