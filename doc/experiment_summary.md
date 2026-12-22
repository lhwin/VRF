# VRF 实验 001–008 汇总（截至 2026-12-22）

## 范围与评测口径

- 数据：VQA v2 val2014 前 1000 条，`start=0`；逐条记录含官方 VQA accuracy 与对 `multiple_choice_answer` 的 exact-match。
- 解码：greedy，`max_new_tokens=32`。
- 所有 VRF 结果按各轮 checkpoint 对应的输入路径评测：exp001/002–007 是 legacy `inputs_embeds-only` 路径；exp008 用带 fake image grid 的 mRoPE generation 路径。
- base 行采用短答指令，以使生成风格适配 VQA 短答案指标。base 此协议在同一切片的实测值为 64.10% / EM 73.50%。旧记录中常引用的 63.60% / 72.10% 是此前一份 base jsonl；因此本表从逐条结果统一复算后采用 64.10%。
- “配对差”统一定义为 `VRF 单题官方 VQA acc − base 单题官方 VQA acc`；SE 是逐题差的配对标准误，`t=差/SE`。正负号按 VRF 减 base。

## 总结果

| 编号 | 实验 / checkpoint | 视觉 token | mRoPE | VQA acc | Exact-match | 配对差 vs base | paired SE | t |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Base | Qwen2-VL-2B-Instruct，短答指令 | 原生 | 原生 | **64.10%** | **73.50%** | — | — | — |
| exp001 | old_notemplate epoch4 | 64 | legacy | 60.64% | 69.00% | −3.46 pt | 0.85 | −4.08 |
| exp002-E2 | 新模板，无 LoRA，epoch2 | 64 | legacy | 59.42% | 67.30% | −4.68 pt | 0.83 | −5.63 |
| exp002-E5 | 新模板，无 LoRA，epoch5 | 64 | legacy | 60.21% | 68.50% | −3.89 pt | 0.82 | −4.72 |
| exp003 | 新模板 + LoRA，epoch2 | 64 | legacy | 59.94% | 69.30% | −4.16 pt | 0.89 | −4.65 |
| exp004 | 新模板 + 全参微调，epoch2 | 64 | legacy | 58.93% | 66.70% | −5.17 pt | 0.96 | −5.41 |
| exp005 | 新模板，无 LoRA，rev=0，epoch4 | 64 | legacy | 59.90% | 68.50% | −4.20 pt | 0.84 | −5.03 |
| exp006 | 新模板，无 LoRA，output_tokens=121，epoch2 | 121 | legacy | 58.78% | 66.70% | −5.32 pt | 0.87 | −6.13 |
| exp007 | 新模板，无 LoRA，output_tokens=256，epoch2 | 256 | legacy | **62.51%** | **72.20%** | −1.59 pt | 0.70 | −2.28 |
| exp008 | 新模板，无 LoRA，256 tokens + mRoPE，epoch2 | 256 | mRoPE | 62.42% | 71.10% | −1.68 pt | 0.72 | −2.32 |

## 容量与位置编码对照

| 配对比较 | 差值 | paired SE | t | 解读 |
|---|---:|---:|---:|---|
| exp007 256 legacy − exp006 121 legacy | +3.73 pt | 0.76 | +4.88 | 256-token 结果显著更高；符合容量增加可能有益，但不能外推为普遍规律 |
| exp008 256 mRoPE − exp007 256 legacy | −0.09 pt | 0.62 | −0.15 | 未观察到显著差异；这两轮并非已确认的严格单变量训练对照 |
| exp002-E5 − exp002-E2 | +0.79 pt | 0.61 | +1.31 | 未达显著，不能据此确认继续训练到 epoch5 有提升 |

## 题型拆分（base 短答指令 vs VRF）

| 模型 | yes/no (n=413) | 数字 (n=111) | 其他 (n=476) |
|---|---:|---:|---:|
| Base | 81.00% | 64.50% | 49.34% |
| exp006 121 legacy | 75.62% | 53.18% | 45.48% |
| exp007 256 legacy | 78.40% | 58.83% | 49.59% |
| exp008 256 mRoPE | 77.38% | 57.75% | 50.53% |

## 主要观察与限制

1. **目前最清楚的经验结果是容量点差异**：64-token VRF 在约 59–60% 区间；121-token exp006 是 58.78%；256-token exp007 是 62.51%。exp007 比 exp006 高 3.73 点，配对 t=4.88。但这仍是当前训练配置和数据切片下的观察，不是对“256 一定更好”的普遍证明。
2. **mRoPE 对照目前没有测到显著变化**：exp007 62.51%，exp008 62.42%，配对 t=−0.15。不能据此声称 mRoPE 有益或有害。exp008 的训练进程启动时间早于配置和损失文件 mtime，实际加载版本存在不确定性；因此也不能把它视为完全干净的单变量因果实验。
3. **相对 base 的差距仍然存在**：exp007 和 exp008 分别比 base 低 1.59、1.68 点；配对 t 分别为 −2.28、−2.32。数字题仍是主要短板；开放式“其他”类在 256-token 两组接近或略高于 base，但分类是按 majority answer 粗分。
4. **exp002 epoch2 与 epoch5**：配对差 +0.79 点，SE 0.61，t=1.31，不足以确认 epoch5 优于 epoch2。
5. **旧实验混杂因素**：exp001–005 在输入格式、LoRA/全参、rev、学习率或训练轮数上不完全一致；它们适合作历史结果，不适合全部纳入同一因素的因果结论。
6. **mRoPE 路径不同**：exp001–007 使用 legacy embeds-only 评测路径；exp008 使用 `eval_rope.py`，通过 `input_ids` + fake grid 让 Qwen generation preparation 计算 `rope_deltas`。旧 checkpoint 不能拿来代表新路径训练结果。

## 结果文件与实验记录

- Base：`/data/models/output/result/base_short_n1000_exp008.jsonl`
- exp001：`/mnt/src/tmp/VRF/output/eval_val_vrf_e4_bare_n1000.jsonl`
- exp002 epoch2：`/data/models/output/result/exp002_epoch2_tokens64_n1000.jsonl`
- exp002 epoch5：`/data/models/output/result/exp002_n1000.jsonl`
- exp003–005：`/data/models/output/result/exp003_n1000.jsonl`、`exp004_n1000.jsonl`、`exp005_n1000.jsonl`
- exp006–008：`/data/models/output/result/exp006_tokens121_n1000.jsonl`、`exp007_tokens256_n1000.jsonl`、`exp008_rope_n1000.jsonl`
- 评测脚本：legacy `/data/ztmp/eval_legacy_tokens.py`；mRoPE `/data/ztmp/eval_rope.py`。
- 分轮详细记录：`doc/experiment_record/experiment001.log` 至 `experiment008.log`。

