"""FastAPI server for the SIH26172 / G7 research showcase.

Run from anywhere (all paths resolve relative to the project root):

    uvicorn app.main:app --host 0.0.0.0 --port 8000

Serves the verified ``reports/*.csv`` results, the anchor 2-D embeddings, the held-out
sample clips and a live 4-model edge inference endpoint, plus the static frontend.
"""

from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.inference import (
    MODEL_LABELS,
    SNR_CONDITIONS,
    TARGET_SAMPLES,
    TARGET_SR,
    AudioDecodeError,
    InferenceEngine,
    InferenceUnavailable,
    encode_wav,
    parse_snr,
    quantize_pcm16,
)

log = logging.getLogger("sih26172.main")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")

# --------------------------------------------------------------------------- #
# Paths (resolved relative to the project root, independent of the CWD)
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DEMO = ROOT / "models" / "demo_assets"
SAMPLES_DIR = DEMO / "sample_clips"
STATIC = ROOT / "app" / "static"

REQUIRED_FILES = {
    "all_families": REPORTS / "phase4_all_families_results.csv",
    "snr": REPORTS / "phase3_snr_stress_results.csv",
    "clustering": REPORTS / "phase4_unsupervised_clustering.csv",
    "eigenspectrum": REPORTS / "phase4_eigenspectrum.csv",
    "recommendation": REPORTS / "edge_size_recommendation.md",
    "embeddings": DEMO / "anchor_2d_embeddings.parquet",
    "thresholds": DEMO / "demo_thresholds.json",
    "samples_index": SAMPLES_DIR / "samples_index.json",
}

MAX_UPLOAD_BYTES = 32 * 1024 * 1024
PCM_INT16_BYTES = 32_000          # 1.0 s of 16 kHz 16-bit PCM
PARTICIPATION_RATIO = 212.33      # exact PR over the full 4,040-d spectrum (HANDOFF_MANIFEST §1)
COLLAPSE_CLIFF_D = 52             # severe breakdown below d < 52
WAKE_SUB_GROUP = "target"

FAMILY_RE = re.compile(r"^\s*Family\s+([A-E])\b")
FAMILY_LABELS = {
    "A": "Family A (DSP Pruning)",
    "B": "Family B (PCA Latent)",
    "C": "Family C (Conv2D AE)",
    "D": "Family D (Random Projection)",
    "E": "Family E (UMAP)",
}
CONFIG_PREFIX = {"B": "pca", "C": "convae", "D": "rp", "E": "umap"}

SAMPLE_GROUPS = [
    ("target", "Target: marvin"),
    ("hard_negative", "Phonetic Distractors"),
    ("general_speech", "General Speech"),
    ("noise_silence", "Noise"),
]

STATE: Dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def family_key(name: Any) -> Optional[str]:
    """'Family B (PCA / SVD)' and 'Family B (PCA Latent)' both -> 'B'."""
    m = FAMILY_RE.match(str(name))
    return m.group(1) if m else None


def records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """DataFrame -> JSON-safe records (NaN -> null, numpy scalars -> python)."""
    return json.loads(df.to_json(orient="records"))


def fnum(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _config_for_representation(rep: str, fam: str, dim: int) -> str:
    if fam == "A":
        m = re.search(r"\((\d+)x(\d+),", rep)
        if m:
            return f"pruned_{m.group(1)}x{m.group(2)}"
    return f"{CONFIG_PREFIX.get(fam, fam.lower())}_d{dim}"


def _shape_label(rep: str, fam: str, dim: int) -> str:
    if fam == "A":
        m = re.search(r"\((\d+)x(\d+),", rep)
        if m:
            return f"{m.group(1)}×{m.group(2)}"
    return f"d={dim}"


def build_catalog(emb: pd.DataFrame, allf: pd.DataFrame, clus: pd.DataFrame) -> List[Dict[str, Any]]:
    """One entry per embedded representation with its geometry + clustering metrics.

    The three sources disagree on naming (``PCA / SVD`` vs ``PCA Latent`` and different
    representation strings), so they are joined on (family letter, dim_d) / config.
    """
    allf = allf.assign(family_key=allf["family"].map(family_key))
    clus = clus.assign(family_key=clus["family"].map(family_key))
    km = clus[clus["algorithm"] == "K-Means"]
    catalog: List[Dict[str, Any]] = []

    for rep, g in emb.groupby("representation", sort=False):
        fam = family_key(g["family"].iloc[0])
        dim = int(g["dim_d"].iloc[0])
        config = _config_for_representation(rep, fam, dim)

        geo_rows = allf[allf["config"] == config]
        geo = None
        if len(geo_rows):
            r = geo_rows.iloc[0]
            geo = {k: fnum(r[k]) for k in (
                "continuity_k15", "trustworthiness_k15", "silhouette_wake", "knn15_overlap",
                "variance_explained_r2", "test_pr_auc", "val_calib_tpr_1pct_far", "bytes_int8", "bytes_fp32")}

        clustering: Dict[str, Any] = {}
        sub = km[(km["family_key"] == fam) & (km["dim_d"] == dim)]
        for k in (2, 10):
            row = sub[sub["K"] == k]
            if len(row):
                r = row.iloc[0]
                clustering[f"k{k}"] = {
                    "representation": r["representation"],
                    "top_cluster_wake_purity": fnum(r["top_cluster_wake_purity"]),
                    "nmi_multiclass_word": fnum(r["nmi_multiclass_word"]),
                    "nmi_binary_wake": fnum(r["nmi_binary_wake"]),
                    "cluster_silhouette": fnum(r["cluster_silhouette"]),
                }

        catalog.append({
            "representation": rep,
            "family_key": fam,
            "family_label": FAMILY_LABELS[fam],
            "dim_d": dim,
            "config": config,
            "shape_label": _shape_label(rep, fam, dim),
            "int8_bytes": dim,
            "n_points": int(len(g)),
            "wake_prevalence": float((g["label"] == 1).mean()),
            "geometry": geo,
            "clustering": clustering or None,
        })

    catalog.sort(key=lambda c: (c["family_key"], -c["dim_d"]))
    return catalog


def build_embedding_payloads(emb: pd.DataFrame) -> Dict[str, bytes]:
    """Pre-serialise one compact JSON document per representation (instant responses)."""
    payloads: Dict[str, bytes] = {}
    for rep, g in emb.groupby("representation", sort=False):
        g = g.sort_values("sample_idx", kind="stable")
        doc = {
            "representation": rep,
            "family_key": family_key(g["family"].iloc[0]),
            "dim_d": int(g["dim_d"].iloc[0]),
            "n": int(len(g)),
            "sample_idx": g["sample_idx"].astype(int).tolist(),
            "pca_x": g["pca_x"].round(4).tolist(),
            "pca_y": g["pca_y"].round(4).tolist(),
            "pca_z": g["pca_z"].round(4).tolist() if "pca_z" in g.columns else [0.0] * len(g),
            "umap_x": g["umap_x"].round(4).tolist(),
            "umap_y": g["umap_y"].round(4).tolist(),
            "umap_z": g["umap_z"].round(4).tolist() if "umap_z" in g.columns else [0.0] * len(g),
            "sub_group": g["sub_group"].tolist(),
            "word": g["word"].tolist(),
            "speaker_id": g["speaker_id"].astype(str).tolist(),
            "label": g["label"].astype(int).tolist(),
            "cluster_k2": g["cluster_k2"].astype(int).tolist(),
            "cluster_k10": g["cluster_k10"].astype(int).tolist(),
        }
        payloads[rep] = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    return payloads


def _synthetic_noise_wav(kind: str) -> bytes:
    rng = np.random.default_rng(26172 if kind == "white" else 26173)
    sigma = 0.05 if kind == "white" else 0.0005  # -26 dBFS vs. -66 dBFS near-silence
    x = np.clip(rng.standard_normal(TARGET_SAMPLES) * sigma, -1.0, 1.0)
    return encode_wav(quantize_pcm16(x.astype(np.float32)))


def load_samples() -> Dict[str, Any]:
    """Read samples_index.json, verify files exist, group for the UI.

    If the index carries no ``noise_silence`` clips (the shipped index has none) two clearly
    labelled *synthetic* probes are appended so the Noise group is still usable.
    """
    with open(REQUIRED_FILES["samples_index"], "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    items: List[Dict[str, Any]] = []
    wav_bytes: Dict[int, bytes] = {}
    for s in raw:
        path = SAMPLES_DIR / s["filename"]
        if not path.exists():
            log.warning("Sample clip missing, skipped: %s", path)
            continue
        sid = int(s["sample_id"])
        items.append({**s, "sample_id": sid, "synthetic": False, "audio_url": f"/api/samples/{sid}/audio"})

    if not any(i["sub_group"] == "noise_silence" for i in items):
        for sid, kind, word, desc in (
            (9001, "white", "white noise", "Synthetic probe: broadband white noise (−26 dBFS)"),
            (9002, "room", "room tone", "Synthetic probe: near-silence room tone (−66 dBFS)"),
        ):
            wav_bytes[sid] = _synthetic_noise_wav(kind)
            items.append({
                "sample_id": sid, "filename": f"synthetic_{kind}.wav", "type": "Acoustic Background",
                "sub_group": "noise_silence", "word": word, "speaker": "synthetic",
                "description": desc, "synthetic": True, "audio_url": f"/api/samples/{sid}/audio",
            })

    groups = []
    for key, title in SAMPLE_GROUPS:
        members = [i for i in items if i["sub_group"] == key]
        if members:
            groups.append({"key": key, "title": title, "items": members})
    return {"samples": items, "groups": groups, "wav_bytes": wav_bytes}


def sample_bytes(sample_id: int) -> bytes:
    store = STATE["samples"]
    if sample_id in store["wav_bytes"]:
        return store["wav_bytes"][sample_id]
    for s in store["samples"]:
        if s["sample_id"] == sample_id:
            return (SAMPLES_DIR / s["filename"]).read_bytes()
    raise HTTPException(status_code=404, detail=f"Unknown sample_id {sample_id}")


def build_summary(allf: pd.DataFrame, eig: pd.DataFrame) -> Dict[str, Any]:
    by = allf.set_index("config")
    base, elbow, cliff = by.loc["pruned_40x101"], by.loc["pruned_8x26"], by.loc["pruned_4x7"]
    knee = int(eig.loc[eig["cumulative_variance_ratio"] >= 0.5, "component"].iloc[0])
    return {
        "project": "SIH26172 / Group G7 — Minimal Audio Representations for Always-On Edge Listening",
        "kpis": {
            "baseline": {"dim_d": int(base["dim_d"]), "bytes_fp32": int(base["bytes_fp32"]),
                         "kb_fp32": round(float(base["bytes_fp32"]) / 1024, 2), "bytes_int8": int(base["bytes_int8"])},
            "participation_ratio": PARTICIPATION_RATIO,
            "elbow": {"C": 8, "T": 26, "dim_d": int(elbow["dim_d"]), "bytes_int8": int(elbow["bytes_int8"]),
                      "vs_pcm": round(PCM_INT16_BYTES / float(elbow["bytes_int8"]), 2),
                      "vs_mfcc": round(float(base["bytes_int8"]) / float(elbow["bytes_int8"]), 2)},
            "pr_auc": {"elbow": float(elbow["test_pr_auc"]), "baseline": float(base["test_pr_auc"]),
                       "delta_points": round((float(elbow["test_pr_auc"]) - float(base["test_pr_auc"])) * 100, 1)},
        },
        "constants": {
            "participation_ratio": PARTICIPATION_RATIO,
            "variance_knee_d": knee,
            "elbow_d": int(elbow["dim_d"]),
            "collapse_cliff_d": COLLAPSE_CLIFF_D,
            "pcm_bytes": PCM_INT16_BYTES,
            "pcm_elements": TARGET_SAMPLES,
        },
        "table": [
            {"name": "Full PCM", "shape": "1 × 16,000", "dim_d": TARGET_SAMPLES, "bytes_fp32": TARGET_SAMPLES * 4,
             "bytes_int8": PCM_INT16_BYTES, "pcm_note": True, "vs_mfcc": round(float(base["bytes_int8"]) / PCM_INT16_BYTES, 2),
             "vs_pcm": 1.0, "test_pr_auc": None, "tpr": None, "overhead": 0},
            *[{"name": nm, "shape": shp, "dim_d": int(r["dim_d"]), "bytes_fp32": int(r["bytes_fp32"]),
               "bytes_int8": int(r["bytes_int8"]), "vs_mfcc": round(float(base["bytes_int8"]) / float(r["bytes_int8"]), 2),
               "vs_pcm": round(PCM_INT16_BYTES / float(r["bytes_int8"]), 2), "test_pr_auc": float(r["test_pr_auc"]),
               "tpr": float(r["val_calib_tpr_1pct_far"]), "overhead": int(r["extra_frontend_bytes_fp32"]),
               "recommended": nm.startswith("Recommended")}
              for nm, shp, r in (("Full MFCC", "40 × 101", base), ("Recommended 8×26", "8 × 26", elbow),
                                 ("Collapse Cliff 4×7", "4 × 7", cliff))],
        ],
        "audit": {"speakers": {"train": 2112, "val": 256, "test": 250}, "total_clips": 106247, "overlap": 0},
        "snr_conditions": list(SNR_CONDITIONS),
    }


# --------------------------------------------------------------------------- #
# Lifespan: load everything once
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(_: FastAPI):
    missing = [str(p) for p in REQUIRED_FILES.values() if not p.exists()]
    if missing:
        raise RuntimeError("Required project files not found:\n  " + "\n  ".join(missing)
                           + f"\n(project root resolved to {ROOT})")

    allf = pd.read_csv(REQUIRED_FILES["all_families"])
    snr = pd.read_csv(REQUIRED_FILES["snr"])
    clus = pd.read_csv(REQUIRED_FILES["clustering"])
    eig = pd.read_csv(REQUIRED_FILES["eigenspectrum"])
    emb = pd.read_parquet(REQUIRED_FILES["embeddings"])

    allf["family_key"] = allf["family"].map(family_key)
    allf["family_label"] = allf["family_key"].map(FAMILY_LABELS)
    clus["family_key"] = clus["family"].map(family_key)
    clus["family_label"] = clus["family_key"].map(FAMILY_LABELS)

    STATE["results"] = records(allf)
    STATE["snr"] = records(snr)
    STATE["clustering"] = records(clus)
    STATE["eigen"] = {
        "component": eig["component"].astype(int).tolist(),
        "cumulative": eig["cumulative_variance_ratio"].round(6).tolist(),
        "explained": eig["explained_variance_ratio"].round(8).tolist(),
    }
    STATE["recommendation"] = REQUIRED_FILES["recommendation"].read_text(encoding="utf-8")
    STATE["catalog"] = build_catalog(emb, allf, clus)
    STATE["embeddings"] = build_embedding_payloads(emb)
    STATE["samples"] = load_samples()
    STATE["summary"] = build_summary(allf, eig)
    multiseed_path = REPORTS / "phase5_native_dsp_and_multiseed.csv"
    if multiseed_path.exists():
        STATE["multiseed"] = records(pd.read_csv(multiseed_path))
    else:
        STATE["multiseed"] = []
    with open(REQUIRED_FILES["thresholds"], "r", encoding="utf-8") as fh:
        STATE["thresholds"] = json.load(fh)

    try:
        STATE["engine"] = InferenceEngine(ROOT)
        STATE["engine_error"] = None
    except (InferenceUnavailable, Exception) as exc:  # keep Tabs 1/2/4 alive without checkpoints
        STATE["engine"] = None
        STATE["engine_error"] = str(exc)
        log.error("Live inference disabled: %s", exc)

    log.info("Loaded %d embedding representations from %s", len(STATE["embeddings"]), ROOT)
    yield
    STATE.clear()


app = FastAPI(title="SIH26172 G7 — Minimal Audio Representations", version="1.0.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1024)


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #

@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "root": str(ROOT), "inference_ready": STATE.get("engine") is not None,
            "inference_error": STATE.get("engine_error"), "representations": len(STATE.get("embeddings", {}))}


@app.get("/api/summary")
def summary() -> Dict[str, Any]:
    return STATE["summary"]


@app.get("/api/results")
def results() -> List[Dict[str, Any]]:
    return STATE["results"]


@app.get("/api/snr")
def snr_results() -> List[Dict[str, Any]]:
    return STATE["snr"]


@app.get("/api/clustering")
def clustering() -> List[Dict[str, Any]]:
    return STATE["clustering"]


@app.get("/api/eigenspectrum")
def eigenspectrum() -> Dict[str, Any]:
    return STATE["eigen"]


@app.get("/api/recommendation")
def recommendation() -> Dict[str, str]:
    return {"markdown": STATE["recommendation"]}


@app.get("/api/representations")
def representations() -> List[Dict[str, Any]]:
    return STATE["catalog"]


@app.get("/api/embeddings")
def embeddings(representation: str = Query(..., description="e.g. 'Family A (8x26, d=208)'")) -> Response:
    payload = STATE["embeddings"].get(representation.strip())
    if payload is None:
        raise HTTPException(status_code=404, detail={"error": f"Unknown representation {representation!r}",
                                                      "available": list(STATE["embeddings"])})
    return Response(content=payload, media_type="application/json")


@app.get("/api/multiseed")
def multiseed() -> Dict[str, Any]:
    return {"records": STATE.get("multiseed", [])}


@app.get("/api/thresholds")
def thresholds() -> Dict[str, Any]:
    engine: Optional[InferenceEngine] = STATE.get("engine")
    if engine is not None:
        models = engine.describe()
    else:
        from app.inference import MODEL_ORDER, RECOMMENDED_KEY
        models = [{"key": k, "label": MODEL_LABELS[k], "description": STATE["thresholds"][k]["description"],
                   "C": STATE["thresholds"][k]["C"], "T": STATE["thresholds"][k]["T"],
                   "dim_d": STATE["thresholds"][k]["dim_d"], "int8_bytes": STATE["thresholds"][k]["int8_bytes"],
                   "fp32_bytes": STATE["thresholds"][k]["fp32_bytes"],
                   "threshold": STATE["thresholds"][k]["val_calibrated_threshold_1pct_far"],
                   "val_tpr_1pct_far": STATE["thresholds"][k]["val_calibrated_tpr_1pct_far"],
                   "recommended": k == RECOMMENDED_KEY} for k in MODEL_ORDER]
    return {"models": models, "inference_ready": engine is not None, "inference_error": STATE.get("engine_error")}


@app.get("/api/samples")
def samples() -> Dict[str, Any]:
    s = STATE["samples"]
    return {"samples": s["samples"], "groups": s["groups"]}


@app.get("/api/samples/{sample_id}/audio")
def sample_audio(sample_id: int) -> Response:
    return Response(content=sample_bytes(sample_id), media_type="audio/wav")


@app.post("/api/infer")
async def infer(request: Request, snr: str = "Clean", sample_id: Optional[int] = None) -> JSONResponse:
    """Evaluate one clip with all four edge models.

    Body: raw WAV bytes (live microphone / upload) *or* empty with ``?sample_id=`` for a
    held-out clip. ``snr`` is one of ``Clean | 15 dB | 5 dB | 0 dB``.
    """
    engine: Optional[InferenceEngine] = STATE.get("engine")
    if engine is None:
        raise HTTPException(status_code=503, detail=f"Live inference unavailable: {STATE.get('engine_error')}")
    try:
        parse_snr(snr)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio upload too large (limit 32 MB).")
    body = await request.body()
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio upload too large (limit 32 MB).")

    if body:
        data = body
    elif sample_id is not None:
        data = sample_bytes(sample_id)
    else:
        raise HTTPException(status_code=400, detail="Provide WAV bytes in the body or a sample_id.")

    try:
        result = await run_in_threadpool(engine.evaluate_bytes, data, snr)
    except AudioDecodeError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return JSONResponse(result)


# --------------------------------------------------------------------------- #
# Static frontend (mounted last so /api/* wins)
# --------------------------------------------------------------------------- #

class NoCacheStaticFiles(StaticFiles):
    """Static files that always revalidate, so edits show up on refresh."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", NoCacheStaticFiles(directory=str(STATIC), html=True, check_dir=False), name="static")
