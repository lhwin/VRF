"""在 VQA v2 val2014 上做公平评测（base vs VRF）。

与 eval/eval_vqa.py 的区别：
  1. 数据来自官方 val 集（v2_mscoco_val2014_annotations.json + v2_OpenEnded_mscoco_val2014_questions.json，
     图片 /data/coco/val2014/COCO_val2014_*.jpg）；
  2. base 和 VRF 使用完全相同的 prompt 模板（默认 "Question: {question}\\nAnswer:"）、相同的 max_new_tokens；
  3. 主指标为 VQA 官方 accuracy（10 个标注答案，min(matches/3, 1) 后取均值），另记 exact-match（对 multiple_choice_answer）。

用法:
  python eval/eval_val.py --mode base --num 200
  python eval/eval_val.py --mode vrf --ckpt output/ckpt/vrf_epoch1.pt --num 200
  python eval/eval_val.py --mode vrf --prompt "{question}" --num 100   # 裸问题对照
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLForConditionalGeneration

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from utils.utils import load_config
from models.qwen_adapter import VRFQwen

DEVICE = "cuda"

# ---------------- VQA 官方 normalization ----------------
_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't", "hes": "he's",
    "im": "i'm", "isnt": "isn't", "its": "it's", "mightnt": "mightn't",
    "mustnt": "mustn't", "neednt": "needn't", "shant": "shan't", "shes": "she's",
    "shouldve": "should've", "shouldnt": "shouldn't", "thatll": "that'll",
    "theres": "there's", "theyd": "they'd", "theyll": "they'll", "theyre": "they're",
    "theyve": "they've", "wasnt": "wasn't", "werent": "weren't", "whatll": "what'll",
    "whatre": "what're", "whats": "what's", "whatve": "what've", "wheres": "where's",
    "whos": "who's", "whove": "who've", "wont": "won't", "wouldve": "would've",
    "wouldnt": "wouldn't", "yall": "y'all", "youd": "you'd", "youll": "you'll",
    "youre": "you're", "youve": "you've",
}
_NUM_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s']")


def vqa_norm(s):
    s = s.lower().replace("\n", " ").replace("\t", " ").strip()
    for k, v in _CONTRACTIONS.items():
        s = s.replace(k, v)
    s = _PUNCT.sub("", s)
    s = " ".join(w for w in s.split() if w.lower() not in ("a", "an", "the"))
    s = " ".join(_NUM_WORDS.get(w, w) for w in s.split())
    return s.strip()


def vqa_acc(pred, answers):
    """官方 VQA accuracy: 对 10 个标注答案逐个算 min(matches/3,1) 再平均。"""
    p = vqa_norm(pred)
    gts = [vqa_norm(a["answer"]) for a in answers]
    if not p:
        return 0.0
    cnt = Counter(gts)
    scores = []
    for g in gts:
        if p == g:
            scores.append(min(cnt[g] / 3.0, 1.0))
        else:
            scores.append(0.0)
    return sum(scores) / len(scores)


# ---------------- 数据 ----------------
def load_val(ann_path, ques_path, num, start):
    with open(ann_path) as f:
        anns = json.load(f)["annotations"]
    with open(ques_path) as f:
        qs = {q["question_id"]: q["question"] for q in json.load(f)["questions"]}
    sel = anns[start:start + num]
    out = []
    for a in sel:
        path = f"/data/coco/val2014/COCO_val2014_{a['image_id']:012d}.jpg"
        out.append((path, qs[a["question_id"]], a["multiple_choice_answer"], a["answers"]))
    return out


# ---------------- 推理 ----------------
def vrf_visual_embeds(model, pixel_values, grid_thw, input_ids, attention_mask):
    with torch.no_grad():
        pv = pixel_values.to(dtype=torch.bfloat16)
        grid = grid_thw.to(torch.int64).reshape(-1, 3)
        B, Np, D = pv.shape
        F = model.vision_encoder(pv.reshape(B * Np, D), grid_thw=grid)
        F = F.reshape(B, F.shape[0] // B, -1)
        tokens, _, _ = model.vrf_resampler(F)
        ve = model.token_adapter(tokens)                    # [B, 64, D]
        te = model.qwen.get_input_embeddings()(input_ids)
        mask = (input_ids == 151655)                        # <|image_pad|> 占位位置
        assert int(mask.sum()) == ve.shape[0] * ve.shape[1], \
            f"image_pad count {int(mask.sum())} != visual tokens {ve.shape[0] * ve.shape[1]}"
        inputs_embeds = te.clone()
        inputs_embeds[mask] = ve.reshape(-1, te.size(-1)).to(te.dtype)
        full_mask = attention_mask
    return inputs_embeds, full_mask


def run_base(model, processor, tokenizer, samples, prompt_tpl, max_new_tokens):
    preds = []
    for path, question, _, _ in samples:
        image = Image.open(path).convert("RGB").resize((448, 448))
        prompt = prompt_tpl.format(question=question)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        pred = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        preds.append(pred.strip())
    return preds


def run_vrf(model, processor, tokenizer, samples, prompt_tpl, max_new_tokens):
    preds = []
    for path, question, _, _ in samples:
        image = Image.open(path).convert("RGB").resize((448, 448))
        p = processor(text=question, images=image, return_tensors="pt")
        pixel_values = p["pixel_values"].unsqueeze(0).to(DEVICE)
        grid_thw = p["image_grid_thw"].unsqueeze(0).to(DEVICE)

        # 与训练一致的 chat 模板（含 image 占位符），并把单个 <|image_pad|> 展开成 output_tokens 个，
        # 与 VRF 输出的 64 个视觉 token 一一对应
        msgs = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question}]}]
        prompt = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        expanded = []
        for t in ids:
            expanded.extend([pad_id] * model.vrf_resampler.output_tokens if t == pad_id else [t])
        enc_ids = torch.tensor([expanded], dtype=torch.long, device=DEVICE)
        enc_mask = torch.ones_like(enc_ids)

        inputs_embeds, attention_mask = vrf_visual_embeds(
            model, pixel_values, grid_thw, enc_ids, enc_mask)
        with torch.no_grad():
            out = model.qwen.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        pred = tokenizer.decode(out[0], skip_special_tokens=True)
        preds.append(pred.strip())
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_qwen.yaml")
    ap.add_argument("--mode", choices=["base", "vrf"], default="vrf")
    ap.add_argument("--ckpt", default=None,
                    help="不指定则按 use_lora 自动选（LoRA: output/ckpt/vrf_lora_epoch5.pt）")
    ap.add_argument("--num", type=int, default=200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--prompt", default="Question: {question}\nAnswer:",
                    help="prompt 模板，{question} 为问题占位符")
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", type=int, default=5)
    args = ap.parse_args()

    config = load_config(args.config)
    name = config["model"]["qwen_model_name"]
    processor = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    processor.image_processor.min_pixels = 448 * 448
    processor.image_processor.max_pixels = 448 * 448
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ann_path = "/data/coco/annotations/v2_mscoco_val2014_annotations.json"
    ques_path = "/data/coco/annotations/v2_OpenEnded_mscoco_val2014_questions.json"
    samples = load_val(ann_path, ques_path, args.num, args.start)
    print(f"[eval] mode={args.mode} n={len(samples)} prompt={args.prompt!r} max_new_tokens={args.max_new_tokens}", flush=True)

    if args.mode == "base":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.bfloat16, device_map="cuda")
        preds = run_base(model, processor, tokenizer, samples, args.prompt, args.max_new_tokens)
    else:
        use_lora = config["model"].get("use_lora", False)
        model = VRFQwen(
            qwen_model_name=name,
            vrf_config=config["vrf"],
            lora_config=config["model"] if use_lora else None,
        )
        if args.ckpt is None:
            args.ckpt = ("output/ckpt/vrf_lora_epoch5.pt" if use_lora
                         else "output/ckpt/vrf_epoch1.pt")
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[eval] ckpt={args.ckpt} loaded {len(sd)} tensors, "
              f"missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        if use_lora:
            lora_missing = [k for k in missing if "lora_" in k]
            print(f"[eval] missing lora keys: {len(lora_missing)}"
                  + (f" e.g. {lora_missing[:3]}" if lora_missing else ""), flush=True)
            assert not unexpected, f"unexpected keys: {unexpected[:3]}"
        model.vrf_resampler.to(torch.bfloat16)
        model.token_adapter.to(torch.bfloat16)
        model = model.to("cuda").eval()
        preds = run_vrf(model, processor, tokenizer, samples, args.prompt, args.max_new_tokens)

    accs = [vqa_acc(p, a) for (_, _, _, a), p in zip(samples, preds)]
    ems = [vqa_norm(p) == vqa_norm(mca) for (_, _, mca, _), p in zip(samples, preds)]
    final_acc = sum(accs) / len(accs)
    print(f"[eval] VQA official acc = {final_acc * 100:.2f}%   exact-match(mca) = {sum(ems) / len(ems) * 100:.2f}%", flush=True)
    lens = [len(tokenizer(p).input_ids) for p in preds]
    print(f"[eval] pred token len: mean={sum(lens)/len(lens):.1f} max={max(lens)} trunc32={sum(1 for l in lens if l >= args.max_new_tokens)}", flush=True)
    if args.show > 0:
        for (_, q, gt, _), p, a, e in list(zip(samples, preds, accs, ems))[:args.show]:
            print("  Q:", q, "| gt:", gt, "| pred:", repr(p), "| acc:", round(a, 2), "| em:", e)

    out_path = args.out or os.path.join(config.get("output", {}).get("output_dir", "./output"),
                                        f"eval_val_{args.mode}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for (path, q, gt, ans), p, a, e in zip(samples, preds, accs, ems):
            f.write(json.dumps({
                "image_path": path, "question": q, "answer": p,
                "ground_truth": gt, "vqa_acc": a, "exact_match": bool(e),
            }, ensure_ascii=False) + "\n")
    print(f"[eval] results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
