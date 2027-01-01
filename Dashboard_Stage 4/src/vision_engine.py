"""Engine Vision AI Stage 4 — Mendukung fire_smoke_int8.tflite, fire_smoke.keras, & ESP32-CAM."""

from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image, ImageDraw

from src.config import MODELS_DIR

LOCAL_TFLITE_PATH = MODELS_DIR / "fire_smoke_int8.tflite"
LOCAL_KERAS_PATH = MODELS_DIR / "fire_smoke.keras"
LOCAL_ONNX_PATH = MODELS_DIR / "wildfire_vision.onnx"

_MODEL_CACHE: Dict[str, Any] = {}

FIRE_KEYWORDS = ("fire", "api", "flame", "wildfire")
SMOKE_KEYWORDS = ("smoke", "asap", "fume")


@dataclass
class VisionDetection:
    label: str
    category: str  # "fire" | "smoke" | "other"
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class VisionResult:
    camera_ok: bool
    status_label: str  # "Normal" | "Asap" | "Api" | "Kamera Terputus"
    has_fire: bool
    has_smoke: bool
    fire_conf: float
    smoke_conf: float
    top_conf: float
    detections: List[VisionDetection] = field(default_factory=list)
    annotated_image_bytes: Optional[bytes] = None
    latency_ms: float = 0.0
    backend: str = "none"
    error: Optional[str] = None
    timestamp: str = ""


def _classify_label_name(raw_label: str) -> str:
    low = raw_label.strip().lower()
    if any(k in low for k in FIRE_KEYWORDS):
        return "fire"
    if any(k in low for k in SMOKE_KEYWORDS):
        return "smoke"
    return "other"


def fetch_esp32_cam_snapshot(cam_url: str, timeout: float = 3.5) -> Tuple[bool, Optional[bytes], str]:
    """Mengambil 1 frame JPEG dari ESP32-CAM (http://<IP>/capture)."""
    url = cam_url.strip()
    if not url:
        return False, None, "URL ESP32-CAM kosong."
    if not url.startswith("http://") and not url.startswith("https://"):
        url = f"http://{url}"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return False, None, f"ESP32-CAM HTTP {resp.status_code}"
        if not resp.content or len(resp.content) < 200:
            return False, None, "Frame dari ESP32-CAM kosong/rusak."
        return True, resp.content, "OK"
    except requests.exceptions.Timeout:
        return False, None, "ESP32-CAM timeout."
    except requests.exceptions.ConnectionError:
        return False, None, f"Tidak dapat terhubung ke ESP32-CAM ({url})."
    except Exception as exc:
        return False, None, f"Error kamera: {exc}"


def _draw_annotations(image_bytes: bytes, detections: List[VisionDetection]) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = "#DC2626" if det.category == "fire" else ("#D97706" if det.category == "smoke" else "#2563EB")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        caption = f"{det.label} {det.confidence * 100:.0f}%"
        ty = max(0, y1 - 18)
        draw.rectangle([x1, ty, x1 + len(caption) * 7 + 8, ty + 18], fill=color)
        draw.text((x1 + 4, ty + 3), caption, fill="#FFFFFF")

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88)
    return out.getvalue()


def _summarize_detections(
    image_bytes: bytes,
    detections: List[VisionDetection],
    *,
    backend: str,
    elapsed_ms: float,
    raw_fire: Optional[float] = None,
    raw_smoke: Optional[float] = None,
) -> VisionResult:
    fire_confs = [d.confidence for d in detections if d.category == "fire"]
    smoke_confs = [d.confidence for d in detections if d.category == "smoke"]
    fire_conf = max(fire_confs) if fire_confs else (raw_fire or 0.0)
    smoke_conf = max(smoke_confs) if smoke_confs else (raw_smoke or 0.0)
    has_fire = len(fire_confs) > 0
    has_smoke = len(smoke_confs) > 0

    if has_fire:
        status_label = "Api"
    elif has_smoke:
        status_label = "Asap"
    else:
        status_label = "Normal"

    annotated = _draw_annotations(image_bytes, detections) if detections else image_bytes
    return VisionResult(
        camera_ok=True,
        status_label=status_label,
        has_fire=has_fire,
        has_smoke=has_smoke,
        fire_conf=round(float(fire_conf), 4),
        smoke_conf=round(float(smoke_conf), 4),
        top_conf=round(float(max(fire_conf, smoke_conf)), 4),
        detections=detections,
        annotated_image_bytes=annotated,
        latency_ms=round(elapsed_ms, 1),
        backend=backend,
        timestamp=time.strftime("%H:%M:%S"),
    )


def _get_tflite_interpreter(tflite_path: Path) -> Any:
    key = f"tflite:{tflite_path}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    interp = None
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        interp = Interpreter(model_path=str(tflite_path))
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore

            interp = Interpreter(model_path=str(tflite_path))
        except ImportError:
            import tensorflow as tf  # type: ignore

            interp = tf.lite.Interpreter(model_path=str(tflite_path))

    interp.allocate_tensors()
    _MODEL_CACHE[key] = interp
    return interp


def _get_keras_model(keras_path: Path) -> Any:
    key = f"keras:{keras_path}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    import tensorflow as tf  # type: ignore

    model = tf.keras.models.load_model(str(keras_path), compile=False)
    _MODEL_CACHE[key] = model
    return model


def _build_5_views(img: Image.Image) -> List[Tuple[Tuple[int, int, int, int], Image.Image]]:
    """Membuat 5 crop area identik dengan esp32_fire.ino (Full + 4 kuadran)."""
    w, h = img.size
    boxes = [
        (0, 0, w, h),
        (0, 0, w // 2, h // 2),
        (w // 2, 0, w, h // 2),
        (0, h // 2, w // 2, h),
        (w // 2, h // 2, w, h),
    ]
    return [(b, img.crop(b)) for b in boxes]


def run_local_tflite_detection(
    image_bytes: bytes,
    *,
    tflite_path: Path = LOCAL_TFLITE_PATH,
    conf_threshold: float = 0.45,
) -> VisionResult:
    """Menjalankan fire_smoke_int8.tflite (96x96 MobileNet, 5-crop, output [asap, api])."""
    t0 = time.monotonic()
    if not tflite_path.exists():
        return VisionResult(
            camera_ok=True,
            status_label="File TFLite Tidak Ada",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            backend="tflite_int8",
            error=f"Salin {tflite_path.name} ke folder models/.",
        )

    try:
        interp = _get_tflite_interpreter(tflite_path)
    except ImportError:
        # Otomatis coba fallback ke file .keras jika tersedia atau beri petunjuk install
        if LOCAL_KERAS_PATH.exists():
            return run_local_keras_detection(image_bytes, keras_path=LOCAL_KERAS_PATH, conf_threshold=conf_threshold)
        return VisionResult(
            camera_ok=True,
            status_label="TensorFlow Belum Terpasang",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            backend="tflite_int8",
            error="Jalankan: .\\.venv\\Scripts\\python.exe -m pip install tensorflow",
        )
    except Exception as exc:
        return VisionResult(
            camera_ok=True,
            status_label="Error Load TFLite",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            backend="tflite_int8",
            error=str(exc),
        )

    try:
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        in_h = int(in_det["shape"][1])
        in_w = int(in_det["shape"][2])
        in_dtype = in_det["dtype"]
        in_scale, in_zp = in_det.get("quantization", (1.0, 0))
        out_dtype = out_det["dtype"]
        out_scale, out_zp = out_det.get("quantization", (1.0, 0))

        orig = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        views = _build_5_views(orig)

        best_smoke, best_fire = 0.0, 0.0
        detections: List[VisionDetection] = []

        for idx, (box, crop_img) in enumerate(views):
            resized = crop_img.resize((in_w, in_h), Image.Resampling.BILINEAR)
            arr_f = (np.asarray(resized, dtype=np.float32) / 127.5) - 1.0
            if in_dtype == np.int8:
                arr_in = np.clip(np.rint(arr_f / in_scale) + in_zp, -128, 127).astype(np.int8)
            elif in_dtype == np.uint8:
                arr_in = np.clip(np.rint(arr_f / in_scale) + in_zp, 0, 255).astype(np.uint8)
            else:
                arr_in = arr_f.astype(np.float32)

            interp.set_tensor(in_det["index"], arr_in[None, ...])
            interp.invoke()
            raw_out = np.squeeze(interp.get_tensor(out_det["index"]))

            if out_dtype in (np.int8, np.uint8) and out_scale:
                probs = (raw_out.astype(np.float32) - out_zp) * out_scale
            else:
                probs = raw_out.astype(np.float32)

            smoke_p = float(np.clip(probs[0], 0.0, 1.0)) if probs.size >= 1 else 0.0
            fire_p = float(np.clip(probs[1], 0.0, 1.0)) if probs.size >= 2 else 0.0
            best_smoke = max(best_smoke, smoke_p)
            best_fire = max(best_fire, fire_p)

            # Gambar kotak pada kuadran spesifik (idx 1..4), atau full frame jika hanya full yang kena
            if idx > 0:
                if fire_p >= conf_threshold:
                    detections.append(VisionDetection(label="Api", category="fire", confidence=fire_p, bbox=box))
                if smoke_p >= conf_threshold:
                    detections.append(VisionDetection(label="Asap", category="smoke", confidence=smoke_p, bbox=box))

        if not detections:
            full_box = views[0][0]
            if best_fire >= conf_threshold:
                detections.append(VisionDetection(label="Api", category="fire", confidence=best_fire, bbox=full_box))
            if best_smoke >= conf_threshold:
                detections.append(VisionDetection(label="Asap", category="smoke", confidence=best_smoke, bbox=full_box))

        return _summarize_detections(
            image_bytes,
            detections,
            backend="tflite_int8 (96x96)",
            elapsed_ms=(time.monotonic() - t0) * 1000,
            raw_fire=best_fire,
            raw_smoke=best_smoke,
        )
    except Exception as exc:
        return VisionResult(
            camera_ok=True,
            status_label="Error Inferensi TFLite",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            latency_ms=round((time.monotonic() - t0) * 1000, 1),
            backend="tflite_int8",
            error=str(exc),
        )


def run_local_keras_detection(
    image_bytes: bytes,
    *,
    keras_path: Path = LOCAL_KERAS_PATH,
    conf_threshold: float = 0.45,
) -> VisionResult:
    """Menjalankan fire_smoke.keras (96x96 MobileNet, 5-crop batch, output [asap, api])."""
    t0 = time.monotonic()
    if not keras_path.exists():
        return VisionResult(
            camera_ok=True,
            status_label="File Keras Tidak Ada",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            backend="keras_local",
            error=f"Salin {keras_path.name} ke folder models/.",
        )

    try:
        model = _get_keras_model(keras_path)
        in_shape = model.input_shape
        in_h = int(in_shape[1]) if len(in_shape) >= 3 and in_shape[1] else 96
        in_w = int(in_shape[2]) if len(in_shape) >= 3 and in_shape[2] else 96

        orig = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        views = _build_5_views(orig)
        batch = np.stack(
            [(np.asarray(v.resize((in_w, in_h), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5) - 1.0 for _, v in views],
            axis=0,
        )
        preds = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)

        best_smoke = float(np.clip(preds[:, 0].max(), 0.0, 1.0)) if preds.shape[1] >= 1 else 0.0
        best_fire = float(np.clip(preds[:, 1].max(), 0.0, 1.0)) if preds.shape[1] >= 2 else 0.0

        detections: List[VisionDetection] = []
        for idx in range(1, len(views)):
            box = views[idx][0]
            s_p = float(np.clip(preds[idx, 0], 0.0, 1.0))
            f_p = float(np.clip(preds[idx, 1], 0.0, 1.0)) if preds.shape[1] >= 2 else 0.0
            if f_p >= conf_threshold:
                detections.append(VisionDetection(label="Api", category="fire", confidence=f_p, bbox=box))
            if s_p >= conf_threshold:
                detections.append(VisionDetection(label="Asap", category="smoke", confidence=s_p, bbox=box))

        if not detections:
            full_box = views[0][0]
            if best_fire >= conf_threshold:
                detections.append(VisionDetection(label="Api", category="fire", confidence=best_fire, bbox=full_box))
            if best_smoke >= conf_threshold:
                detections.append(VisionDetection(label="Asap", category="smoke", confidence=best_smoke, bbox=full_box))

        return _summarize_detections(
            image_bytes,
            detections,
            backend="keras_local (96x96)",
            elapsed_ms=(time.monotonic() - t0) * 1000,
            raw_fire=best_fire,
            raw_smoke=best_smoke,
        )
    except ImportError:
        return VisionResult(
            camera_ok=True,
            status_label="TensorFlow Belum Terpasang",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            backend="keras_local",
            error="Jalankan: .\\.venv\\Scripts\\python.exe -m pip install tensorflow",
        )
    except Exception as exc:
        return VisionResult(
            camera_ok=True,
            status_label="Error Inferensi Keras",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            latency_ms=round((time.monotonic() - t0) * 1000, 1),
            backend="keras_local",
            error=str(exc),
        )


def run_roboflow_hosted_api(
    image_bytes: bytes,
    *,
    api_key: str = "",
    model_id: str = "",
    conf_threshold: float = 0.35,
    timeout: float = 6.0,
) -> VisionResult:
    """Opsional: Roboflow Hosted API."""
    t0 = time.monotonic()
    key = api_key.strip() or os.getenv("ROBOFLOW_API_KEY", "").strip()
    mid = model_id.strip() or os.getenv("ROBOFLOW_MODEL_ID", "").strip()
    if not key or not mid:
        return VisionResult(
            camera_ok=True,
            status_label="Model Vision Belum Diset",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            backend="roboflow_api",
            error="Salin fire_smoke_int8.tflite ke models/ atau isi Roboflow API Key + Model ID.",
        )

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_w, img_h = img.size
    b64_img = base64.b64encode(image_bytes).decode("ascii")
    url = mid if mid.startswith("http") else f"https://detect.roboflow.com/{mid.lstrip('/')}"

    try:
        resp = requests.post(
            url,
            params={"api_key": key, "confidence": int(conf_threshold * 100)},
            data=b64_img,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Roboflow HTTP {resp.status_code}: {resp.text[:160]}")
        data = resp.json()
    except Exception as exc:
        return VisionResult(
            camera_ok=True,
            status_label="Error API Vision",
            has_fire=False,
            has_smoke=False,
            fire_conf=0.0,
            smoke_conf=0.0,
            top_conf=0.0,
            annotated_image_bytes=image_bytes,
            latency_ms=round((time.monotonic() - t0) * 1000, 1),
            backend="roboflow_api",
            error=str(exc),
        )

    detections: List[VisionDetection] = []
    for pred in data.get("predictions", []):
        raw_cls = str(pred.get("class") or pred.get("top") or "objek")
        conf = float(pred.get("confidence", 0.0))
        if conf < conf_threshold:
            continue
        cat = _classify_label_name(raw_cls)
        if "x" in pred and "y" in pred and "width" in pred and "height" in pred:
            cx, cy = float(pred["x"]), float(pred["y"])
            bw, bh = float(pred["width"]), float(pred["height"])
            x1, y1 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
            x2, y2 = min(img_w, int(cx + bw / 2)), min(img_h, int(cy + bh / 2))
        else:
            x1, y1, x2, y2 = 8, 8, max(20, img_w - 8), max(20, img_h - 8)
        detections.append(VisionDetection(label=raw_cls, category=cat, confidence=conf, bbox=(x1, y1, x2, y2)))

    return _summarize_detections(image_bytes, detections, backend="roboflow_api", elapsed_ms=(time.monotonic() - t0) * 1000)


def analyze_camera_frame(
    image_bytes: bytes,
    *,
    prefer_local_onnx: bool = True,
    api_key: str = "",
    model_id: str = "",
    conf_threshold: float = 0.45,
) -> VisionResult:
    """Router otomatis: prioritas fire_smoke_int8.tflite -> fire_smoke.keras -> Roboflow API."""
    if prefer_local_onnx:
        if LOCAL_TFLITE_PATH.exists():
            return run_local_tflite_detection(image_bytes, conf_threshold=conf_threshold)
        if LOCAL_KERAS_PATH.exists():
            return run_local_keras_detection(image_bytes, conf_threshold=conf_threshold)
    return run_roboflow_hosted_api(image_bytes, api_key=api_key, model_id=model_id, conf_threshold=conf_threshold)