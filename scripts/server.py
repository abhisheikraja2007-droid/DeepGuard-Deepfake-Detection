import asyncio
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from mediapipe.tasks.python import vision

from inference.rppg_extractor import RPPGExtractor

ONNX_MODEL_PATH = Path("models/weights/dinov2_sbi_fp16.onnx")
LANDMARKER_PATH = Path("models/weights/face_landmarker.task")
UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Experimental fusion thresholds (preliminary diagnostics, not a calibrated study)
STRONG_VISUAL_THRESH = 0.65
BIO_OVERRIDE_COHERENCE = 0.45
LOW_COHERENCE_THRESH = 0.08
HIGH_RPPG_AI_THRESH = 0.70

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_WS_SESSIONS_PER_CONN = 8
MAX_JOBS = 100
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

STATE: Dict[str, Any] = {
    "ort_session": None,
    "in_name": None,
    "out_name": None,
    "providers": [],
}
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def fuse_stage1_and_rppg(stage1_ai_prob: float, rppg_metrics: dict) -> dict:
    """Experimental risk-aware fusion of Stage 1 visual probability and Stage 2 rPPG."""
    coherence = rppg_metrics.get("coherence")
    rppg_ai_prob = rppg_metrics.get("rppg_ai_prob")

    if not isinstance(coherence, (int, float)):
        raise ValueError("Missing valid rPPG coherence")
    if not isinstance(rppg_ai_prob, (int, float)):
        raise ValueError("Missing valid rPPG AI heuristic score")
    if not np.isfinite(stage1_ai_prob) or not np.isfinite(coherence) or not np.isfinite(rppg_ai_prob):
        raise ValueError("Invalid non-finite fusion input")
    if not all(0.0 <= x <= 1.0 for x in (stage1_ai_prob, coherence, rppg_ai_prob)):
        raise ValueError("Fusion input outside [0, 1]")

    if stage1_ai_prob >= STRONG_VISUAL_THRESH:
        if coherence >= BIO_OVERRIDE_COHERENCE:
            fused = 0.25 * stage1_ai_prob + 0.75 * rppg_ai_prob
            rule = "strong_visual_with_biological_override"
        else:
            fused = stage1_ai_prob
            rule = "strong_visual_evidence"
    elif coherence < LOW_COHERENCE_THRESH and rppg_ai_prob >= HIGH_RPPG_AI_THRESH:
        fused = max(0.0, 0.72 * rppg_ai_prob + 0.28 * stage1_ai_prob)
        rule = "low_coherence_rppg_escalation"
    else:
        fused = 0.50 * stage1_ai_prob + 0.50 * rppg_ai_prob
        rule = "balanced_experimental_fusion"

    return {
        "fused_ai_probability": float(np.clip(fused, 0.0, 1.0)),
        "fusion_rule": rule,
        "experimental": True,
    }


def predict_stage1_onnx(face_crop_rgb: np.ndarray) -> float:
    sess = STATE["ort_session"]
    if sess is None:
        raise RuntimeError("ONNX session not initialized")
    if face_crop_rgb.shape[:2] != (224, 224):
        face_crop_rgb = cv2.resize(face_crop_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    img = (face_crop_rgb.astype(np.float32) / 255.0 - MEAN) / STD
    inp = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float16)
    logit = float(sess.run([STATE["out_name"]], {STATE["in_name"]: inp})[0][0])
    if not np.isfinite(logit):
        raise ValueError("Non-finite ONNX logit output")
    return float(1.0 / (1.0 + np.exp(-logit)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found: {ONNX_MODEL_PATH}")
    sess = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    STATE["ort_session"] = sess
    STATE["in_name"] = sess.get_inputs()[0].name
    STATE["out_name"] = sess.get_outputs()[0].name
    STATE["providers"] = sess.get_providers()
    yield
    STATE["ort_session"] = None


app = FastAPI(title="DeepGuard Two-Stage Hybrid API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    loaded = STATE["ort_session"] is not None
    providers = STATE["providers"]
    return {
        "status": "ok" if loaded and LANDMARKER_PATH.exists() else "unhealthy",
        "version": "2.0.0",
        "onnx_model_loaded": loaded,
        "onnx_providers": providers,
        "active_provider": providers[0] if providers else None,
        "landmarker_asset_available": LANDMARKER_PATH.exists(),
        "rppg_module_available": True,
    }


def _process_ws_frame(session_state: Dict[str, Any], frame_rgb: np.ndarray, is_video: int) -> Optional[Dict[str, Any]]:
    now = time.perf_counter()
    if session_state["last_ts"] is not None:
        session_state["intervals"].append(now - session_state["last_ts"])
    session_state["last_ts"] = now

    extractor: RPPGExtractor = session_state["extractor"]
    landmarks = extractor.detect_landmarks(frame_rgb)
    if landmarks is None:
        if not session_state["visual_sent"]:
            return {"label": "NO_FACE", "stage": "visual"}
        return None

    if not session_state["visual_sent"]:
        crop = extractor.get_face_crop(frame_rgb, landmarks, crop_size=224, margin=1.35)
        if crop is not None:
            prob = predict_stage1_onnx(crop)
            session_state["stage1_prob"] = prob
            session_state["visual_sent"] = True
            return {
                "label": "AI" if prob >= 0.5 else "REAL",
                "stage": "visual",
                "ai_probability": round(prob, 4),
            }

    if is_video == 1:
        roi = extractor.extract_multi_roi_sample(frame_rgb, landmarks)
        if roi is not None:
            extractor.update_buffer(roi)
            n_buf = len(extractor.buffer)
            if n_buf in (30, 45) or (n_buf == 45 and session_state["frames"] % 15 == 0):
                res = extractor.evaluate_buffer(fs=15.0)
                if res.get("ready") and session_state["stage1_prob"] is not None:
                    fused = fuse_stage1_and_rppg(session_state["stage1_prob"], res)
                    fp = fused["fused_ai_probability"]
                    return {
                        "stage": "rppg_verified",
                        "stage2_available": True,
                        "pulse_coherence": res["coherence"],
                        "estimated_bpm": res["estimated_bpm"],
                        "rppg_ai_heuristic": res["rppg_ai_prob"],
                        "fusion_rule": fused["fusion_rule"],
                        "ai_probability": round(fp, 4),
                        "label": "AI" if fp >= 0.5 else "REAL",
                    }
    session_state["frames"] += 1
    return None


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    sessions: Dict[str, Dict[str, Any]] = {}
    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) < 38:
                continue
            try:
                post_id = str(uuid.UUID(data[:36].decode("utf-8")))
            except Exception:
                continue
            is_video = data[36]
            if is_video not in (0, 1):
                continue
            arr = np.frombuffer(data[37:], dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame_bgr is None:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            if post_id not in sessions:
                if len(sessions) >= MAX_WS_SESSIONS_PER_CONN:
                    oldest = next(iter(sessions))
                    sessions[oldest]["extractor"].close()
                    del sessions[oldest]
                sessions[post_id] = {
                    "extractor": RPPGExtractor(
                        model_path=str(LANDMARKER_PATH),
                        fps=15.0,
                        min_frames=30,
                        window_size=45,
                        running_mode=vision.RunningMode.IMAGE,
                    ),
                    "visual_sent": False,
                    "stage1_prob": None,
                    "frames": 0,
                    "last_ts": None,
                    "intervals": [],
                }

            resp = await asyncio.to_thread(_process_ws_frame, sessions[post_id], frame_rgb, is_video)
            if resp is not None:
                resp["post_id"] = post_id
                await websocket.send_json(resp)
    except WebSocketDisconnect:
        pass
    finally:
        for s in sessions.values():
            s["extractor"].close()
        sessions.clear()


@app.post("/api/upload")
async def upload_media(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {ext}")

    job_id = str(uuid.uuid4())
    dest = UPLOAD_DIR / f"{job_id}{ext}"
    total = 0
    with open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="File exceeds maximum upload size")
            out.write(chunk)

    now = time.time()
    with JOBS_LOCK:
        if len(JOBS) >= MAX_JOBS:
            oldest = next(iter(JOBS))
            JOBS.pop(oldest, None)
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": Path(file.filename or "video").name,
            "file_path": dest,
            "status": "uploaded",
            "progress": 0,
            "created_at": now,
            "updated_at": now,
            "error": None,
            "results": None,
        }
    return {"job_id": job_id, "filename": JOBS[job_id]["filename"], "status": "uploaded"}


def run_video_file_analysis(job_id: str, file_path: Path) -> None:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(file_path))
    extractor: Optional[RPPGExtractor] = None
    try:
        if not cap.isOpened():
            raise IOError("Cannot open uploaded video")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(src_fps / 15.0)))
        eff_fps = src_fps / stride
        extractor = RPPGExtractor(
            model_path=str(LANDMARKER_PATH),
            fps=eff_fps,
            min_frames=30,
            window_size=45,
            running_mode=vision.RunningMode.VIDEO,
        )

        decoded, sampled = 0, 0
        stage1_probs: List[float] = []
        last_rppg: Dict[str, Any] = {"ready": False, "quality": "not_evaluated"}

        while sampled < 60:
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break
            decoded += 1
            if (decoded - 1) % stride != 0:
                continue
            sampled += 1
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ts_ms = int(round((decoded - 1) * 1000.0 / src_fps))
            landmarks = extractor.detect_landmarks(frame_rgb, timestamp_ms=ts_ms)
            if landmarks is not None:
                roi = extractor.extract_multi_roi_sample(frame_rgb, landmarks)
                if roi is not None:
                    extractor.update_buffer(roi)
                    res = extractor.evaluate_buffer(fs=eff_fps)
                    if res.get("ready"):
                        last_rppg = {k: v for k, v in res.items() if k != "filtered_waveforms"}
                if len(stage1_probs) < 16:
                    crop = extractor.get_face_crop(frame_rgb, landmarks, crop_size=224, margin=1.35)
                    if crop is not None:
                        stage1_probs.append(predict_stage1_onnx(crop))

        if not stage1_probs:
            result_payload = {
                "verdict": "inconclusive",
                "stage2_available": False,
                "warning": "No usable face detected",
                "processing_duration_s": round(time.perf_counter() - t0, 3),
            }
        else:
            p_vis = float(np.mean(stage1_probs))
            if last_rppg.get("ready"):
                fused = fuse_stage1_and_rppg(p_vis, last_rppg)
                p_final = fused["fused_ai_probability"]
                rule = fused["fusion_rule"]
                s2 = True
            else:
                p_final = p_vis
                rule = "visual_only_fallback"
                s2 = False

            result_payload = {
                "verdict": "AI" if p_final >= 0.5 else "REAL",
                "ai_probability": round(p_final, 4),
                "confidence": round(max(p_final, 1.0 - p_final), 4),
                "stage1_visual_score": round(p_vis, 4),
                "stage2_available": s2,
                "stage2_rppg_metrics": last_rppg,
                "fusion_rule": rule,
                "processing_duration_s": round(time.perf_counter() - t0, 3),
            }

        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["status"] = "completed"
                JOBS[job_id]["progress"] = 100
                JOBS[job_id]["updated_at"] = time.time()
                JOBS[job_id]["results"] = result_payload
    except Exception as exc:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["status"] = "failed"
                JOBS[job_id]["updated_at"] = time.time()
                JOBS[job_id]["error"] = str(exc)
    finally:
        cap.release()
        if extractor is not None:
            extractor.close()
        file_path.unlink(missing_ok=True)


@app.post("/api/analyze/{job_id}")
async def start_analysis(job_id: str, background_tasks: BackgroundTasks):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] in ("processing", "completed"):
            raise HTTPException(status_code=400, detail=f"Job already {job['status']}")
        job["status"] = "processing"
        job["updated_at"] = time.time()
        file_path = job["file_path"]
    background_tasks.add_task(run_video_file_analysis, job_id, file_path)
    return {"job_id": job_id, "status": "processing"}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "progress": job["progress"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "error": job["error"],
        }


@app.get("/api/results/{job_id}")
async def get_results(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "results": job["results"],
            "error": job["error"],
        }


if __name__ == "__main__":
    uvicorn.run("scripts.server:app", host="0.0.0.0", port=8000, reload=False)
