# VRF-Qwen2.0

基于 **视觉共振场（Visual Resonance Field, VRF）** 的多模态大模型视觉重采样实验项目。

将 Qwen2-VL 视觉编码器输出的 ViT 特征图视为一个连续场，通过**可逆常微分方程（ODE）**演化到稳态，再池化为固定数量的视觉 token 送入语言模型。可逆性由逆向演化重构初始场的损失来约束，使压缩后的 token 尽量保留原始视觉信息。

---

## 方法

```
图像 ──ViT(冻结)──> F [B,H,W,D]
                     │
                     ▼
        field_proj:  F → φ₀  [B,H,W,C]        （初始场）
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
```

- **图像力注入**：`nn.MultiheadAttention`，以场为 query、ViT 特征为 key/value。
- **扩散项**：两层 3×3 卷积 + GroupNorm + SiLU，用于空间平滑。
- **自相互作用**：两层 MLP，模拟非线性共振。
- **可逆性损失**：从 φ_T 反向演化重构 φ₀，`MSE(φ₀_recon, φ₀)`，并换算 PSNR 作为信息保真度指标。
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
│   ├── vqa_v2.py            # VQA v2 数据集
│   └── coco_caption.py       # COCO Caption 数据集
├── utils/
│   ├── metric.py            # PSNR / 信息保留率
│   └── visualize.py         # 场能量演化可视化
└── scripts/
    └── train.sh             # 4 卡 DeepSpeed 启动脚本
```

---

## 环境依赖

- Python ≥ 3.10
- PyTorch（CUDA）
- transformers（支持 Qwen2-VL）
- deepspeed
- torchvision、PyYAML、tqdm、matplotlib、Pillow
- 建议使用多卡 GPU 环境（`scripts/train.sh` 默认 4 卡）

> 项目目前没有 `requirements.txt`，依赖需自行安装。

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

---

## 训练

```bash
bash scripts/train.sh
```

等价于：

```bash
deepspeed --num_gpus=4 main.py --config configs/train_qwen.yaml
```

检查点由 DeepSpeed 保存到 `output/epoch{N}/`。

---

## 当前状态

项目处于**早期原型阶段，尚不能直接运行**：

- `main.py` 缺少部分 import 与 `load_config` 定义，执行即 NameError。
- `vrf` 配置缺少 `vit_dim`，`VRFResampler` 构造会失败。
- `labels` 与 `inputs_embeds` 序列长度不对齐，交叉熵会报 shape 错误；padding 位未设为 `-100`。
- `qwen_adapter.py` 用 `AutoModelForCausalLM` 加载 Qwen2-VL，并调用不存在的 `get_vision_model()`；应使用 `Qwen2VLForConditionalGeneration` 与 `model.visual`。
- `ds_zero2.json` 中大量 `"auto"` 字段需改为具体数值。
- 图像预处理（ImageNet 均值方差、固定 448）与 Qwen2-VL 自身的 processor 不一致。
- `hamiltonian.py` 未接入，`use_hamiltonian` 开关无实际作用。
- 仓库尚无 git 提交记录。

## TODO

- [ ] 修复 `main.py`，使训练链路可启动
- [ ] 对齐 labels / attention mask，正确的 labels mask（-100）
- [ ] 改用 Qwen2-VL 官方 processor 做图像预处理
- [ ] 避免每步重复计算 ViT 特征
- [ ] 接入哈密顿动力学
- [ ] 补齐 `requirements.txt`
- [ ] 在 COCO Caption 上做场演化可视化与可逆性消融
