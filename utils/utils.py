import yaml
import torch

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_qa_batch(questions, answers, tokenizer, processor, device, max_len=96, num_visual_tokens=64):
    """chat 模板构造 QA：labels 只对答案(<|im_end|>)部分计 loss，padding 为 -100。"""
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id          # 151645 = <|im_end|>
    seqs, labs = [], []
    for q, a in zip(questions, answers):
        msgs = [{"role": "user", "content": [{"type": "text", "text": q}]}]
        # prompt = processor.apply_chat_template(
        #     msgs, tokenize=False, add_generation_prompt=True)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        q_ids_raw = tokenizer(prompt, add_special_tokens=False).input_ids
        q_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        q_ids = []
        for t in q_ids_raw:
            q_ids.extend([151655] * num_visual_tokens if t == 151655 else [t])
        a_ids = tokenizer(a, add_special_tokens=False).input_ids + [eos_id]
        ids = (q_ids + a_ids)[:max_len]
        lab = ([-100] * len(q_ids) + a_ids)[:max_len]
        seqs.append(ids)
        labs.append(lab)
    L = max(len(x) for x in seqs)
    input_ids, labels, attn = [], [], []
    for ids, lab in zip(seqs, labs):
        n = L - len(ids)
        input_ids.append(ids + [pad_id] * n)
        labels.append(lab + [-100] * n)
        attn.append([1] * len(ids) + [0] * n)
    return (
        torch.tensor(input_ids, device=device),
        torch.tensor(attn, device=device),
        torch.tensor(labels, device=device),
    )
