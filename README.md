# VRF-Qwen2.0

基于 **视觉共振场（Visual Resonance Field, VRF）** 的多模态大模型视觉重采样实验项目。

将 Qwen2-VL 视觉编码器输出的 ViT 特征图视为一个连续场，通过**可逆常微分方程（ODE）**演化到稳态，再池化为固定数量的视觉 token 送入语言模型。可逆性由逆向演化重构初始场的损失来约束，使压缩后的 token 尽量保留原始视觉信息。
---

## 设计思想：视觉共振场（Visual Resonance Field）

> 本节是 VRF 的动机与叙事，属于愿景层描述；当前代码实现到了哪一步见「方法」与「当前状态」。

### 换一个工质

此前所有改进都在同一个方向上加力：让模型生成更好的“关于图像的思考 token”，让 token 更贴合视觉证据，事后把没用的 token 挑出来惩罚掉。这条路走到某个点会撞上一堵墙——它永远达不到 100%，原因可能不在技术，而在**工质**：token 是离散符号，强迫连续视觉进入离散符号，像把蒸汽冷凝成水，必然损失大量潜热。串行的 token 链每一步都在丢信息，熵增极大。

那么，换掉工质：**视觉理解不是一串推理步骤，而是一个场的演化与共振。**

### 场是什么

一个粒子不是孤立存在的，它是弥漫在空间中的场的激发。视觉理解也应如此——它不是一个个 token 的序列，而是一个覆盖整个潜在空间的连续状态场 φ(x, t)。我们不去初始化几个 slot 或 latent token，而是初始化一个定义在低维网格上的连续向量场，让它在“图像力”和“内部张力”的作用下演化：

$$\frac{\partial \phi}{\partial t} = \underbrace{\alpha \nabla^2 \phi}_{\text{扩散（平滑）}} + \underbrace{\beta (F_{\text{proj}} - \phi)}_{\text{图像力（对齐）}} + \underbrace{\gamma \cdot \text{NonLin}(\phi)}_{\text{自相互作用（共振）}}$$

扩散项让场在空间上平滑，避免突变，像视觉理解的连续性；图像力把 ViT 特征投影到场空间，拉着场向图像一致的方向演化；自相互作用是一个非线性项，让场内部的不同区域相互影响，产生类似“完形”的整体效应。

这里可以借用格式塔心理学：人看到一张图时，整体意义是先于局部细节涌现的。这不是推理，是共振。场里的所有部分同时相互影响——不像 token 链是 A→B→C 的牛顿式因果，场更像量子式的整体：理解是涌现出来的，不是推导出来的。

演化到稳态 φ_T，理解就发生在那里。它不需要被解码成一句解释，可以直接取一个全局向量进分类头，或作为生成任务的条件，或映射为机器人的动作序列。

### 训练：让能量塑造场

对应地，训练也不必是 next-token prediction，而可以换成能量基的对比学习：给定图像和正确答案，让稳态场的能量低、容易解码；给错误答案或扰动后的图像，让能量高，形成壁垒。再加上一条可逆性约束：从 φ_T 逆向演化应能重构回初始场，就像热机里的可逆循环，确保信息没有无谓地耗散。

### 视觉卡诺热机

“LVR 的改进像提高热机效率，但永远达不到 100%”——如果工质换成场，我们就可以想象一台视觉卡诺热机：

- **等温膨胀**：图像力拉着场向图像特征对齐，吸收“信息热”；
- **绝热膨胀**：自相互作用让内部结构涌现，不做功但降低“温度”（信息熵）；
- **等温压缩**：解码时，场向答案释放信息，对外做功；
- **绝热压缩**：循环回到起点，准备下一次推理。

如果这四个过程都近似可逆，我们就得到一台理想视觉推理机：效率只取决于图像的信息熵和任务的熵，没有额外耗散。现实中可逆网络有误差、PDE 求解有离散化噪声，所以永远到不了真正的 100%——但至少，我们换了一个更合适的工质。

### 一个更深的回答

这背后其实是在回答一个更深的问题：我们到底想让 AI 用语言去解释视觉，还是想让 AI 直接用视觉去行动？

这里给出的答案是后者：不应该让 AI 用语言去解释视觉，而应该让它在内部形成一个与视觉共振的场，然后让这个场直接驱动行为。**语言只是事后附加的注释，不是推理的介质。**

如果你无法达到 100%，那可能不是你的技术不够好，而是你用错了工质。换掉 token，换上场——也许那条“绝对零度”的渐近线，会离我们更近一点。

### 与当前实现的对应

| 叙事中的组件 | 代码现状 |
|---|---|
| 连续场初始化 φ(x,0) | `field_proj(F)` 投影为 16×16×256 的场 |
| 扩散项 α∇²φ | 卷积平滑模块（`diffusion_weight`） |
| 图像力 β(F_proj − φ) | cross-attention，场作 query、F 作 key/value |
| 自相互作用 γ·NonLin(φ) | 两层 MLP（`mlp_weight`） |
| 演化到稳态 | 5 步前向欧拉（`ode_steps`、`dt`） |
| 稳态解码 | `adaptive_avg_pool2d` → 64 个视觉 token → LLM |
| 可逆循环约束 | `rev_loss = MSE(φ_0_recon, φ_0)` |
| 能量基对比训练 | 暂未采用，现为 lm_loss + 可逆性损失 |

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
