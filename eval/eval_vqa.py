"""在 vqa_train.json 上抽样评测：base（原始 Qwen2-VL 零样本）vs VRF 微调。

用法：
  # 基线（不加载 VRF 权重，使用 Qwen2-VL 官方 chat 模板零样本）
  python eval/eval_vqa.py --mode base --num 500

  # VRF 微调模型（与训练时完全一致的输入构造）
  python eval/eval_vqa.py --mode vrf --ckpt output/ckpt/vrf_epoch1.pt --num 500

正确性判定默认使用项目根目录 .env 中配置的大模型（OPENAI_API_token /
OPENAI_API_BASE / LLM_MODEL），每次请求批量评判 10 条；调用失败时回退到词面匹配。
  python eval/eval_vqa.py --mode vrf --judge rule   # 强制只用词面匹配
"""
import argparse
import json
import re
import os
import sys
import time
from collections import Counter

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLForConditionalGeneration

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from utils.utils import load_config
from models.qwen_adapter import VRFQwen


DEVICE = "cuda"
PUNCT = re.compile(r"[^\w\s]")
ARTICLES = re.compile(r"\b(a|an|the)\b")


# ---------------- 词面匹配（兜底） ----------------
def norm(s):
    s = s.lower().strip()
    s = PUNCT.sub(" ", s)
    s = ARTICLES.sub(" ", s)
    return " ".join(s.split())


def rule_correct(pred, gt):
    p = norm(pred)
    g = norm(gt)
    if not p:
        return False
    # 生成结果的第一个短句/词与标准答案一致，或包含标准答案
    p_first = norm(re.split(r"[.\n]", pred.lower())[0])
    return p == g or (p_first and (p_first == g or f" {g} " in f" {p_first} "))


# ---------------- LLM 评判 ----------------
_ENV_LOADED = False


def _ensure_env():
    global _ENV_LOADED
    if not _ENV_LOADED:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
        _ENV_LOADED = True


def _llm_conf():
    _ensure_env()
    tok = os.environ.get("OPENAI_API_token", "")
    base = os.environ.get("OPENAI_API_BASE", "").rstrip("/")
    model = os.environ.get("LLM_MODEL", "")
    return tok, base, model


JUDGE_SYSTEM = (
    "You are a strict VQA answer grader. You receive a question, the ground-truth "
    "answer and a model prediction. Decide whether the prediction correctly answers "
    "the question, i.e. it conveys the same answer as the ground truth. Extra wording "
    "or explanation is fine as long as the answer is consistent with the ground truth. "
    "Reply with one line per item in exactly this format: '<number>. yes' or '<number>. no'. "
    "No explanations, no other text."
)


def _judge_request(items, retries=3):
    """items: [(question, gt, pred)] -> [bool]；全部失败返回 None。"""
    from openai import OpenAI
    tok, base, model = _llm_conf()
    if not (tok and base and model):
        return None
    lines = []
    for i, (q, gt, pred) in enumerate(items, 1):
        lines.append(f"{i}. Question: {q}\n   Ground truth: {gt}\n   Prediction: {pred}")
    user = "\n".join(lines) + f"\n\nGrade all {len(items)} items. Output exactly {len(items)} lines."
    client = OpenAI(api_key=tok, base_url=base)
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": JUDGE_SYSTEM},
                          {"role": "user", "content": user}],
                temperature=0,
                max_tokens=128,
            )
            text = r.choices[0].message.content or ""
        except Exception as ex:
            print(f"[judge] request failed ({attempt + 1}/{retries}): {ex}")
            time.sleep(2 * (attempt + 1))
            continue
        res = _parse_judge(text, len(items))
        if res is not None:
            return res
        print(f"[judge] unparsable reply ({attempt + 1}/{retries}): {text[:200]!r}")
        time.sleep(1)
    return None


def _parse_judge(text, n):
    out = [None] * n
    for m in re.finditer(r"(?m)^\s*(\d+)\s*[\.\):]\s*(yes|no|true|false|correct|incorrect)\b",
                         text.strip(), re.I):
        idx = int(m.group(1)) - 1
        if 0 <= idx < n:
            v = m.group(2).lower()
            out[idx] = v in ("yes", "true", "correct")
    if any(x is None for x in out):
        # 退化解析：只看整行 yes/no
        toks = re.findall(r"(?m)^\s*(yes|no)\s*$", text, re.I)
        if len(toks) == n:
            out = [t.lower() == "yes" for t in toks]
    if any(x is None for x in out):
        return None
    return out


def judge_correct(items, batch_size=10, use_llm=True):
    """批量判定：items = [(question, gt, pred)] -> [bool]。每 batch_size 条一次请求。"""
    results = [None] * len(items)
    if use_llm:
        for s in range(0, len(items), batch_size):
            chunk = items[s:s + batch_size]
            res = _judge_request(chunk)
            if res is None:
                print(f"[judge] batch {s}..{s + len(chunk) - 1} LLM failed, fallback to rule match")
                res = [rule_correct(p, g) for _, g, p in chunk]
            results[s:s + len(chunk)] = res
            if s + batch_size < len(items):
                time.sleep(0.2)
    else:
        results = [rule_correct(p, g) for _, g, p in items]
    return results


def is_correct(pred, gt, question=None, use_llm=True):
    """单条判定（LLM 失败时回退词面匹配）。"""
    if use_llm and question is not None:
        r = _judge_request([(question, gt, pred)], retries=1)
        if r is not None:
            return r[0]
    return rule_correct(pred, gt)


# ---------------- 数据 ----------------
def load_samples(config, num, start):
    with open(config["data"]["ann_file"]) as f:
        anns = json.load(f)["annotations"]
    with open(config["data"]["ques_file"]) as f:
        qs = {q["question_id"]: q["question"] for q in json.load(f)["questions"]}
    anns = anns[start:start + num]
    out = []
    for a in anns:
        path = os.path.join(config["data"]["data_root"], "train2014",
                            f"COCO_train2014_{a['image_id']:012d}.jpg")
        out.append((path, qs[a["question_id"]], a["multiple_choice_answer"]))
    return out


def eval_base(model, processor, tokenizer, samples, max_new_tokens, show=0):
    preds = []
    for path, question, gt in samples:
        image = Image.open(path).convert("RGB").resize((448, 448))
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        pred = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        preds.append((question, gt, pred))
    return preds


def vrf_visual_embeds(model, pixel_values, grid_thw, input_ids, attention_mask):
    with torch.no_grad():
        pv = pixel_values.to(dtype=torch.bfloat16)
        grid = grid_thw.to(torch.int64).reshape(-1, 3)
        B, Np, D = pv.shape
        F = model.vision_encoder(pv.reshape(B * Np, D), grid_thw=grid)
        F = F.reshape(B, F.shape[0] // B, -1)
        tokens, _, _ = model.vrf_resampler(F)
        ve = model.token_adapter(tokens)
        te = model.qwen.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat([ve, te], dim=1)
        full_mask = torch.cat([
            torch.ones(ve.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device),
            attention_mask], dim=1)
    return inputs_embeds, full_mask


def eval_vrf(model, processor, tokenizer, samples, max_new_tokens, show=0):
    preds = []
    for path, question, gt in samples:
        image = Image.open(path).convert("RGB").resize((448, 448))
        p = processor(text=question, images=image, return_tensors="pt")
        pixel_values = p["pixel_values"].unsqueeze(0).to(DEVICE)
        grid_thw = p["image_grid_thw"].unsqueeze(0).to(DEVICE)
        enc = tokenizer(question, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        inputs_embeds, attention_mask = vrf_visual_embeds(
            model, pixel_values, grid_thw, enc.input_ids, enc.attention_mask)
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
        preds.append((question, gt, pred))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_qwen.yaml")
    ap.add_argument("--mode", choices=["base", "vrf"], default="vrf")
    ap.add_argument("--ckpt", default="output/ckpt/vrf_epoch1.pt")
    ap.add_argument("--num", type=int, default=500)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--judge", choices=["llm", "rule"], default="llm",
                    help="正确性判定方式：llm=.env 中的大模型评判（默认），rule=词面匹配")
    ap.add_argument("--out", default=None,
                    help="结果 jsonl 输出路径，默认 output/eval_results_{mode}.jsonl")
    args = ap.parse_args()

    config = load_config(args.config)
    name = config["model"]["qwen_model_name"]
    processor = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    processor.image_processor.min_pixels = 448 * 448
    processor.image_processor.max_pixels = 448 * 448
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_samples(config, args.num, args.start)
    print(f"[eval] mode={args.mode} n={len(samples)} max_new_tokens={args.max_new_tokens} judge={args.judge}")

    if args.mode == "base":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.bfloat16, device_map="cuda")
        preds = eval_base(model, processor, tokenizer, samples, args.max_new_tokens, args.show)
    else:
        model = VRFQwen(qwen_model_name=name, vrf_config=config["vrf"])
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[eval] loaded {len(sd)} tensors, missing={len(missing)}, unexpected={len(unexpected)}")
        model.vrf_resampler.to(torch.bfloat16)
        model.token_adapter.to(torch.bfloat16)
        model = model.to("cuda").eval()
        preds = eval_vrf(model, processor, tokenizer, samples, args.max_new_tokens, args.show)

    print(f"[eval] collecting done, judging {len(preds)} predictions ...")
    oks = judge_correct(preds, batch_size=10, use_llm=(args.judge == "llm"))
    correct = sum(bool(x) for x in oks)
    if args.show > 0:
        for (question, gt, pred), ok in list(zip(preds, oks))[:args.show]:
            print("  Q:", question, "| gt:", gt, "| pred:", repr(pred), "| ok=", ok)

    out_path = args.out or os.path.join(config.get("output", {}).get("output_dir", "./output"),
                                        f"eval_results_{args.mode}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for (path, question, gt), (_, _, pred), ok in zip(samples, preds, oks):
            f.write(json.dumps({
                "image_path": path,
                "question": question,
                "answer": pred,
                "ground_truth": gt,
                "ok": bool(ok),
            }, ensure_ascii=False) + "\n")
    print(f"[eval] results saved to {out_path} ({len(preds)} lines)")

    print(f"[eval] accuracy = {correct / len(preds) * 100:.2f}%  ({correct}/{len(preds)})")


if __name__ == "__main__":
    main()
