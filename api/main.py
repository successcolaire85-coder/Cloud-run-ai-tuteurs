# api/main.py
# -*- coding: utf-8 -*-
import os, sys, signal, time, threading
from contextlib import suppress
from typing import List, Dict, Any
from pathlib import Path

import numpy as np
import torch
from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ===================== CONFIG =====================
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.5"))
PORT = int(os.getenv("PORT", "8080"))

# racine des modèles
MODELS_DIR = Path(__file__).parent / "models"

# si tu veux limiter: "apprentissage,rendement-scolaire,autogestion"
ALLOWLIST = os.getenv("ALLOWED_MODELS", "").strip()
ALLOWLIST = [s.strip().lower() for s in ALLOWLIST.split(",") if s.strip()] if ALLOWLIST else None

# preload bloquant au démarrage (conseillé pour Cloud Run)
PRELOAD = os.getenv("PRELOAD_MODELS", "1") not in ("0", "false", "False")

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== APP ========================
app = Flask(__name__)

# ===================== UTILS ======================
def _form_to_text(form: Dict[str, Any]) -> str:
    if not isinstance(form, dict):
        return str(form or "")
    parts = []
    for _, v in form.items():
        if v is None: continue
        s = str(v).strip()
        if s: parts.append(s)
    txt = ". ".join(parts)
    if txt and not txt.endswith("."):
        txt += "."
    return txt

# ===================== MODEL WRAPPER ==============
class SingleModel:
    def __init__(self, name: str, src_dir: Path, max_length: int = 256):
        self.name = name
        self.src = str(src_dir)
        self.max_length = max_length
        self.available = False
        self.error = None
        self.pos_idx = 1
        self.tok = None
        self.mdl = None

    def _detect_pos_index(self) -> int:
        id2lab = getattr(self.mdl.config, "id2label", None)
        if isinstance(id2lab, dict):
            norm = {int(k): str(v).lower() for k, v in id2lab.items()}
            # cherche présence / positif
            for k, v in norm.items():
                if v in ("positive", "positif", "presence", "présence", "pos", "1"):
                    return int(k)
            if norm.get(0, "") in ("negative", "negatif", "négatif", "absence", "neg", "0"):
                return 1
        return 1

    def load(self):
        try:
            self.tok = AutoTokenizer.from_pretrained(self.src, use_fast=True)
            self.mdl = AutoModelForSequenceClassification.from_pretrained(self.src, num_labels=2).to(DEVICE).eval()
            self.pos_idx = self._detect_pos_index()
            self.available = True
            self.error = None
        except Exception as e:
            self.available = False
            self.error = str(e)

    @torch.no_grad()
    def predict_probs(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not self.available:
            raise RuntimeError(f"Model '{self.name}' not available: {self.error}")
        pres = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(
                texts[i:i + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            logits = self.mdl(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, self.pos_idx].detach().cpu().numpy()
            pres.append(p)
        return np.concatenate(pres, axis=0) if pres else np.array([], dtype=float)

# ===================== DISCOVERY ===================
def _is_model_dir(p: Path) -> bool:
    # heuristique simple: doit contenir au moins un de ces fichiers
    markers = ("config.json", "tokenizer.json", "model.safetensors")
    return p.is_dir() and any((p / m).exists() for m in markers)

def discover_models(root: Path) -> Dict[str, SingleModel]:
    models: Dict[str, SingleModel] = {}
    if not root.exists():
        return models
    for child in sorted(root.iterdir()):
        if not _is_model_dir(child):
            continue
        name = child.name.lower()
        if ALLOWLIST and name not in ALLOWLIST:
            continue
        models[name] = SingleModel(name=name, src_dir=child, max_length=256)
    return models

MODELS: Dict[str, SingleModel] = discover_models(MODELS_DIR)
_LOADING: Dict[str, Dict[str, Any]] = {n: {"in_progress": False, "error": None} for n in MODELS}

def _bg_load(name: str):
    _LOADING[name]["in_progress"] = True
    _LOADING[name]["error"] = None
    try:
        MODELS[name].load()
        if not MODELS[name].available:
            _LOADING[name]["error"] = MODELS[name].error or "unknown"
    except Exception as e:
        _LOADING[name]["error"] = str(e)
    finally:
        _LOADING[name]["in_progress"] = False

def preload_all():
    threads = []
    for name in MODELS:
        t = threading.Thread(target=_bg_load, args=(name,), daemon=True)
        t.start()
        threads.append(t)
    # blocant: on attend la fin pour exposer l'API "prête"
    for t in threads:
        t.join()

# précharge au boot si demandé
if PRELOAD and MODELS:
    preload_all()

# ===================== ROUTES ======================
@app.get("/models")
def list_models():
    return jsonify(sorted(MODELS.keys()))

@app.get("/health")
def health():
    models_state = []
    for name, m in MODELS.items():
        models_state.append({
            "name": name,
            "src": m.src,
            "available": bool(m.available),
            "pos_idx": m.pos_idx,
            "max_length": m.max_length,
            "loading": bool(_LOADING[name]["in_progress"]) if name in _LOADING else False,
            "load_error": (_LOADING.get(name, {}) or {}).get("error") or m.error,
        })
    overall = "ok"
    if any(ms["loading"] for ms in models_state):
        overall = "initializing"
    elif any((not ms["available"]) for ms in models_state) and PRELOAD:
        overall = "error"
    return jsonify({
        "status": overall,
        "use_models": True,
        "default_threshold": DEFAULT_THRESHOLD,
        "models": models_state
    })

def _ensure_model_exists(model_name: str):
    if model_name not in MODELS:
        return jsonify({"error": f"unknown model '{model_name}'", "choices": sorted(MODELS.keys())}), 400
    m = MODELS[model_name]
    if not m.available:
        # tentative de (re)chargement à la volée
        _bg_load(model_name)
        if not m.available:
            return jsonify({"error": f"model '{model_name}' not available", "load_error": m.error}), 503
    return None

@app.post("/predict_label")
def predict_label():
    data = request.get_json(force=True) or {}
    thr = float(data.get("threshold", DEFAULT_THRESHOLD))
    model_name = str(data.get("model", "")).strip().lower()
    err = _ensure_model_exists(model_name)
    if err: return err

    txt = str(data.get("text", "")).strip()
    if not txt:
        return jsonify({"error": "no text provided"}), 400

    m = MODELS[model_name]
    p = float(m.predict_probs([txt])[0])
    y = 1 if p >= thr else 0
    return jsonify({"label": y, "prob": p, "threshold": thr, "model": model_name, "used_text": txt})

@app.post("/predict_form")
def predict_form():
    data = request.get_json(force=True) or {}
    thr = float(data.get("threshold", DEFAULT_THRESHOLD))
    model_name = str(data.get("model", "")).strip().lower()
    err = _ensure_model_exists(model_name)
    if err: return err

    form = data.get("form", {})
    if not isinstance(form, dict) or not form:
        return jsonify({"error": "form (dict) is required"}), 400
    txt = _form_to_text(form)

    m = MODELS[model_name]
    p = float(m.predict_probs([txt])[0])
    y = 1 if p >= thr else 0
    return jsonify({"label": y, "prob": p, "threshold": thr, "model": model_name, "used_text": txt})

@app.post("/predict_batch")
def predict_batch():
    data = request.get_json(force=True) or {}
    thr = float(data.get("threshold", DEFAULT_THRESHOLD))
    model_name = str(data.get("model", "")).strip().lower()
    err = _ensure_model_exists(model_name)
    if err: return err

    texts = [str(t).strip() for t in (data.get("texts") or []) if str(t).strip()]
    if not texts:
        return jsonify({"error": "no texts provided"}), 400

    m = MODELS[model_name]
    probs = m.predict_probs(texts).tolist()
    preds = [1 if float(p) >= thr else 0 for p in probs]
    return jsonify({
        "threshold": thr,
        "model": model_name,
        "per_model": {model_name: {"probs": probs}},
        "preds": preds
    })

@app.post("/predict_multi")
def predict_multi():
    data = request.get_json(force=True) or {}
    thr = float(data.get("threshold", DEFAULT_THRESHOLD))
    req_models = data.get("models") or sorted(MODELS.keys())
    req_models = [m for m in (str(x).strip().lower() for x in req_models) if m in MODELS]
    if not req_models:
        return jsonify({"error": "no valid models specified", "choices": sorted(MODELS.keys())}), 400

    texts = None
    used_text = None
    if "texts" in data and isinstance(data["texts"], list):
        texts = [str(t).strip() for t in data["texts"] if str(t).strip()]
        if not texts: return jsonify({"error": "no texts provided"}), 400
    else:
        if "form" in data and isinstance(data["form"], dict):
            used_text = _form_to_text(data["form"])
        else:
            used_text = str(data.get("text", "")).strip()
        if not used_text:
            return jsonify({"error": "no text/form provided"}), 400

    per_model = {}
    if texts is not None:
        for name in req_models:
            err = _ensure_model_exists(name)
            if err: per_model[name] = {"error": "not available"}; continue
            probs = MODELS[name].predict_probs(texts).tolist()
            preds = [1 if float(p) >= thr else 0 for p in probs]
            per_model[name] = {"probs": probs, "preds": preds}
        return jsonify({"threshold": thr, "models": req_models, "per_model": per_model})
    else:
        for name in req_models:
            err = _ensure_model_exists(name)
            if err: per_model[name] = {"error": "not available"}; continue
            p = float(MODELS[name].predict_probs([used_text])[0])
            y = 1 if p >= thr else 0
            per_model[name] = {"prob": p, "label": y}
        return jsonify({"threshold": thr, "models": req_models, "per_model": per_model, "used_text": used_text})

# ===================== BOOT / SIGNALS =============
def _log(msg: str): print(msg, flush=True)

def _graceful_shutdown(*_):
    _log("[SHUTDOWN] stopping…")
    with suppress(Exception): time.sleep(0.2)
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _graceful_shutdown)
    _log(f"[BOOT] PORT={PORT}  DEVICE={DEVICE}  PRELOAD={PRELOAD}")
    for n, m in MODELS.items():
        _log(f"[BOOT] model '{n}' -> {m.src}")
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False, threaded=True)
