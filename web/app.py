"""VRF vs Qwen2-VL 网页对比服务。

只读使用主程序（models/、utils/、configs/、output/ckpt），不改动任何主程序文件。
本目录内的全部代码自动包含。

用法（在项目根目录下）：
  python web/app.py --port 8000
然后浏览器打开 http://<host>:8000（或通过 SSH 隧道转发端口）。
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLForConditionalGeneration

from utils.utils import load_config
from models.qwen_adapter import VRFQwen
from eval.eval_vqa import is_correct as llm_is_correct

CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "train_qwen.yaml")
CKPT_PATH = os.path.join(PROJECT_ROOT, "output", "ckpt", "vrf_epoch1.pt")
MAX_NEW_TOKENS = {"base": 64, "vrf": 16}
BASE_DEVICE = "cuda:0"
VRF_DEVICE = "cuda:1"

PUNCT = re.compile(r"[^\w\s]")
ARTICLES = re.compile(r"\b(a|an|the)\b")


def norm(s):
    s = s.lower().strip()
    s = PUNCT.sub(" ", s)
    s = ARTICLES.sub(" ", s)
    return " ".join(s.split())


def is_correct(pred, gt):
    p = norm(pred)
    g = norm(gt)
    if not p:
        return False
    p_first = norm(re.split(r"[.\n]", pred.lower())[0])
    return p == g or (p_first and (p_first == g or f" {g} " in f" {p_first} "))


class Engine:
    """懒加载 processor / 两个模型，并缓存每道题的推理结果。"""

    def __init__(self):
        self.config = load_config(CONFIG_PATH)
        self.name = self.config["model"]["qwen_model_name"]
        self._proc = None
        self._tok = None
        self._proc_lock = threading.Lock()
        self._models = {}
        self._model_locks = {"base": threading.RLock(), "vrf": threading.RLock()}
        self._cache = {}
        self._cache_lock = threading.Lock()
        self._samples = None
        self._samples_lock = threading.Lock()

    # ---------- 数据 ----------
    def samples(self):
        with self._samples_lock:
            if self._samples is None:
                cfg = self.config["data"]
                with open(cfg["ann_file"]) as f:
                    anns = json.load(f)["annotations"]
                with open(cfg["ques_file"]) as f:
                    qs = {q["question_id"]: q["question"] for q in json.load(f)["questions"]}
                out = []
                for a in anns:
                    path = os.path.join(cfg["data_root"], "train2014",
                                        f"COCO_train2014_{a['image_id']:012d}.jpg")
                    out.append((path, qs[a["question_id"]], a["multiple_choice_answer"]))
                self._samples = out
            return self._samples

    # ---------- 模型 ----------
    def processor(self):
        with self._proc_lock:
            if self._proc is None:
                self._proc = AutoProcessor.from_pretrained(self.name, trust_remote_code=True)
                self._proc.image_processor.min_pixels = 448 * 448
                self._proc.image_processor.max_pixels = 448 * 448
                self._tok = AutoTokenizer.from_pretrained(self.name)
                if self._tok.pad_token is None:
                    self._tok.pad_token = self._tok.eos_token
        return self._proc, self._tok

    def model(self, mode):
        with self._model_locks[mode]:
            if mode not in self._models:
                if mode == "base":
                    m = Qwen2VLForConditionalGeneration.from_pretrained(
                        self.name, torch_dtype=torch.bfloat16, device_map=BASE_DEVICE)
                    m.eval()
                else:
                    m = VRFQwen(qwen_model_name=self.name, vrf_config=self.config["vrf"])
                    sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
                    missing, unexpected = m.load_state_dict(sd, strict=False)
                    print(f"[web] loaded {len(sd)} tensors, missing={len(missing)}, unexpected={len(unexpected)}")
                    m.vrf_resampler.to(torch.bfloat16)
                    m.token_adapter.to(torch.bfloat16)
                    m = m.to(VRF_DEVICE).eval()
                self._models[mode] = m
                print(f"[web] model {mode} loaded on {BASE_DEVICE if mode == 'base' else VRF_DEVICE}")
            return self._models[mode]

    # ---------- 推理 ----------
    def _infer_base(self, image, question):
        model = self.model("base")
        processor, tokenizer = self.processor()
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(BASE_DEVICE)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS["base"], do_sample=False)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def _vrf_visual_embeds(self, model, pixel_values, grid_thw, input_ids, attention_mask):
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

    def _infer_vrf(self, image, question):
        model = self.model("vrf")
        processor, tokenizer = self.processor()
        p = processor(text=question, images=image, return_tensors="pt")
        pixel_values = p["pixel_values"].unsqueeze(0).to(VRF_DEVICE)
        grid_thw = p["image_grid_thw"].unsqueeze(0).to(VRF_DEVICE)
        enc = tokenizer(question, return_tensors="pt", add_special_tokens=False).to(VRF_DEVICE)
        inputs_embeds, attention_mask = self._vrf_visual_embeds(
            model, pixel_values, grid_thw, enc.input_ids, enc.attention_mask)
        with torch.no_grad():
            out = model.qwen.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS["vrf"],
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0], skip_special_tokens=True)

    def infer(self, idx, mode):
        key = (idx, mode)
        with self._cache_lock:
            if key in self._cache:
                return self._cache[key]
        path, question, gt = self.samples()[idx]
        image = Image.open(path).convert("RGB").resize((448, 448))
        t0 = time.time()
        with self._model_locks[mode]:
            if mode == "base":
                answer = self._infer_base(image, question)
            else:
                answer = self._infer_vrf(image, question)
        result = {
            "idx": idx,
            "mode": mode,
            "answer": answer,
            "ok": llm_is_correct(answer, gt, question=question),
            "gt": gt,
            "elapsed": round(time.time() - t0, 2),
        }
        with self._cache_lock:
            self._cache[key] = result
        return result

    def status(self):
        return {
            "base_loaded": "base" in self._models,
            "vrf_loaded": "vrf" in self._models,
            "cached": len(self._cache),
        }


ENGINE = None
ENGINE_LOCK = threading.Lock()


def get_engine():
    global ENGINE
    if ENGINE is None:
        with ENGINE_LOCK:
            if ENGINE is None:
                ENGINE = Engine()
    return ENGINE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[web] " + (fmt % args) + "\n")

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, ctype, cache=False):
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                self._send_file(os.path.join(WEB_DIR, "static", "index.html"), "text/html; charset=utf-8")
            elif u.path == "/api/meta":
                e = get_engine()
                q = parse_qs(u.query)
                idx = int(q.get("idx", ["0"])[0])
                samples = e.samples()
                idx = max(0, min(idx, len(samples) - 1))
                _, question, gt = samples[idx]
                self._send_json({"idx": idx, "total": len(samples), "question": question, "gt": gt})
            elif u.path == "/api/image":
                e = get_engine()
                q = parse_qs(u.query)
                idx = int(q.get("idx", ["0"])[0])
                path, _, _ = e.samples()[idx]
                self._send_file(path, "image/jpeg", cache=True)
            elif u.path == "/api/status":
                self._send_json(get_engine().status() if ENGINE else {"base_loaded": False, "vrf_loaded": False})
            else:
                self._send_json({"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception:
            self._send_json({"error": traceback.format_exc()}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            if u.path != "/api/infer":
                self._send_json({"error": "not found"}, 404)
                return
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            idx = int(body["idx"])
            mode = body["mode"]
            if mode not in ("base", "vrf"):
                self._send_json({"error": "mode must be base or vrf"}, 400)
                return
            self._send_json(get_engine().infer(idx, mode))
        except BrokenPipeError:
            pass
        except Exception:
            self._send_json({"error": traceback.format_exc()}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"[web] serving on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
