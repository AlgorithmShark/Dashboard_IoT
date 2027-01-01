"""Engine AI Cerdas Stage 4 — Cloudflare Workers AI Utama + Multi-Provider Failover + Smart Intent."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests

from src.config import ALERT_CLASSES, HARDWARE_PINOUT, WAITING_STATUS


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    protocol: str  # "openai_compat" | "gemini" | "anthropic" | "ollama" | "offline"
    default_base_url: str
    default_models: Tuple[str, ...]
    env_key: Optional[str]
    requires_api_key: bool
    note: str


PROVIDERS: Dict[str, ProviderSpec] = {
    "cloudflare": ProviderSpec(
        id="cloudflare",
        name="Cloudflare Workers AI (Utama)",
        protocol="openai_compat",
        default_base_url=(
            f"https://api.cloudflare.com/client/v4/accounts/{os.getenv('CLOUDFLARE_ACCOUNT_ID', '').strip()}/ai/v1"
            if os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
            else "https://api.cloudflare.com/client/v4/accounts/ACCOUNT_ID/ai/v1"
        ),
        default_models=(
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            "@cf/meta/llama-3.1-8b-instruct-fast",
            "@cf/qwen/qwen2.5-coder-32b-instruct",
            "@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
            "@cf/mistral/mistral-7b-instruct-v0.2",
        ),
        env_key="CLOUDFLARE_API_TOKEN",
        requires_api_key=True,
        note="Provider utama (Account ID + API Token Cloudflare, atau tempel URL Worker proxy di Endpoint Lanjutan).",
    ),
    "nvidia": ProviderSpec(
        id="nvidia",
        name="NVIDIA NIM",
        protocol="openai_compat",
        default_base_url="https://integrate.api.nvidia.com/v1",
        default_models=(
            "meta/llama-3.3-70b-instruct",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "meta/llama-3.1-8b-instruct",
            "qwen/qwen2.5-72b-instruct",
            "deepseek-ai/deepseek-r1",
        ),
        env_key="NVIDIA_API_KEY",
        requires_api_key=True,
        note="API dari build.nvidia.com (nvapi-...).",
    ),
    "gemini": ProviderSpec(
        id="gemini",
        name="Google Gemini (AI Studio)",
        protocol="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_models=(
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
        ),
        env_key="GEMINI_API_KEY",
        requires_api_key=True,
        note="Google AI Studio (free tier / API key AIza..., mendukung streaming SSE).",
    ),
    "groq": ProviderSpec(
        id="groq",
        name="Groq Cloud",
        protocol="openai_compat",
        default_base_url="https://api.groq.com/openai/v1",
        default_models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b"),
        env_key="GROQ_API_KEY",
        requires_api_key=True,
        note="Inferensi sangat cepat dengan kuota gratis.",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        name="OpenRouter",
        protocol="openai_compat",
        default_base_url="https://openrouter.ai/api/v1",
        default_models=(
            "openrouter/free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-27b-it:free",
            "deepseek/deepseek-chat",
        ),
        env_key="OPENROUTER_API_KEY",
        requires_api_key=True,
        note="Gateway multi-model (mendukung rute gratis :free).",
    ),
    "openai": ProviderSpec(
        id="openai",
        name="OpenAI",
        protocol="openai_compat",
        default_base_url="https://api.openai.com/v1",
        default_models=("gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o-mini", "gpt-4o"),
        env_key="OPENAI_API_KEY",
        requires_api_key=True,
        note="OpenAI Chat Completions API.",
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        name="Anthropic Claude",
        protocol="anthropic",
        default_base_url="https://api.anthropic.com/v1",
        default_models=("claude-haiku-4-5", "claude-sonnet-4-5", "claude-3-5-haiku-latest"),
        env_key="ANTHROPIC_API_KEY",
        requires_api_key=True,
        note="Anthropic Messages API (mendukung streaming SSE).",
    ),
    "deepseek": ProviderSpec(
        id="deepseek",
        name="DeepSeek",
        protocol="openai_compat",
        default_base_url="https://api.deepseek.com/v1",
        default_models=("deepseek-chat", "deepseek-reasoner"),
        env_key="DEEPSEEK_API_KEY",
        requires_api_key=True,
        note="DeepSeek V3 / R1 API.",
    ),
    "ollama": ProviderSpec(
        id="ollama",
        name="Ollama (LLM Lokal)",
        protocol="ollama",
        default_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        default_models=("llama3.2", "qwen2.5:7b", "gemma3:4b", "qwen3:8b", "mistral"),
        env_key=None,
        requires_api_key=False,
        note="Model lokal offline di laptop tanpa API key.",
    ),
    "custom": ProviderSpec(
        id="custom",
        name="Custom OpenAI-Compatible",
        protocol="openai_compat",
        default_base_url=os.getenv("CUSTOM_LLM_BASE_URL", "http://localhost:1234/v1"),
        default_models=("local-model",),
        env_key="CUSTOM_LLM_API_KEY",
        requires_api_key=False,
        note="LM Studio, vLLM, atau gateway proxy kompatibel OpenAI lainnya.",
    ),
    "offline": ProviderSpec(
        id="offline",
        name="Mode Lokal Offline (Tanpa API Key)",
        protocol="offline",
        default_base_url="local://navya-safety-engine",
        default_models=("navya-smart-fallback-v2",),
        env_key=None,
        requires_api_key=False,
        note="Cadangan 100% offline bila internet terputus untuk analisis telemetri & P3K.",
    ),
}

RESPONSE_STYLES: Dict[str, Dict[str, Any]] = {
    "Ringkas & Cepat": {
        "max_tokens": 700,
        "instruction": "Jawab padat dalam poin-poin singkat (maksimal 3 kalimat per bagian), langsung ke inti tindakan.",
    },
    "Seimbang": {
        "max_tokens": 1350,
        "instruction": "Jawab terstruktur, jelas, dan seimbang antara angka teknis, interpretasi AI, dan rekomendasi operasional.",
    },
    "Mendalam & Lengkap": {
        "max_tokens": 2300,
        "instruction": "Jawab komprehensif dengan analisis tren per menit, korelasi antar-sensor, evaluasi probabilitas model, dan langkah mitigasi detail.",
    },
}

FIRST_AID_KB: List[Dict[str, Any]] = [
    {
        "keywords": ["kebakaran", "api", "terbakar", "apar", "evakuasi", "prosedur", "darurat"],
        "title": "Protokol Darurat Saat Terjadi Kebakaran (RACE & PASS)",
        "steps": [
            "1. RESCUE: Segera evakuasi diri dan tim menjauh dari titik api sambil bergerak melawan arah angin.",
            "2. ALARM: Hubungi Damkar (**113**), Polisi (**110**), atau BPBD/Darurat Nasional (**112**).",
            "3. CONTAIN & PROTECT: Tutup hidung dan mulut dengan masker N95 atau kain lembap; merangkak rendah bila asap pekat.",
            "4. APAR (PASS): Pull (tarik pin), Aim (arahkan ke pangkal api), Squeeze (tekan tuas), Sweep (sapukan dari jarak 2–3 meter).",
        ],
    },
    {
        "keywords": ["luka bakar", "melepuh", "kulit", "kena panas", "burn"],
        "title": "Pertolongan Pertama Luka Bakar",
        "steps": [
            "1. Hentikan sumber panas; jika pakaian terbakar terapkan *Stop, Drop, and Roll*.",
            "2. Dinginkan dengan **air bersih mengalir bersuhu ruang** selama 15–20 menit (jangan gunakan air es).",
            "3. Lepas aksesoris ketat sebelum membengkak, namun jangan menarik kain yang menempel pada luka.",
            "4. Tutup longgar dengan kasa steril lembap. **Larangan:** jangan oleskan pasta gigi, mentega, kecap, atau minyak.",
            "5. Hubungi RS/Ambulans (**119**) jika luka luas, dalam, atau mengenai wajah/tangan/persendian.",
        ],
    },
    {
        "keywords": ["sesak", "asap", "napas", "nafas", "inhalasi", "karbon", "batuk", "keracunan"],
        "title": "Pertolongan Pertama Menghirup Asap & Sesak Napas",
        "steps": [
            "1. Pindahkan korban segera ke area terbuka berudara bersih melawan arah angin.",
            "2. Posisikan setengah duduk (*semi-Fowler*) dan longgarkan kerah baju atau ikat pinggang.",
            "3. Waspadai tanda bahaya: jelaga di hidung/mulut, suara serak, mengi, atau bibir membiru.",
            "4. Jangan memaksa memberi minum jika korban sesak berat atau kesadaran menurun; segera hubungi **119** untuk terapi oksigen.",
        ],
    },
    {
        "keywords": ["pingsan", "tidak sadar", "rjp", "cpr", "henti napas", "henti jantung", "nadi"],
        "title": "Pertolongan Pertama Korban Pingsan & Henti Napas (DRCAB / RJP)",
        "steps": [
            "1. Pastikan lokasi aman dari api, asap pekat, dan kabel listrik.",
            "2. Cek respons dengan menepuk bahu dan memanggil keras; segera minta bantuan **119 / 112**.",
            "3. Cek napas maksimal 10 detik. Jika bernapas normal, miringkan ke **posisi pemulihan (recovery position)**.",
            "4. Jika tidak bernapas, lakukan kompresi dada RJP di tengah tulang dada (kedalaman 5–6 cm, 100–120x/menit) hingga ambulans tiba.",
        ],
    },
]


def get_env_api_key(provider_id: str) -> str:
    spec = PROVIDERS.get(provider_id)
    if not spec or not spec.env_key:
        return ""
    return os.getenv(spec.env_key, "").strip()


def fetch_provider_models(
    provider_id: str,
    *,
    api_key: str = "",
    base_url: Optional[str] = None,
    timeout: float = 12.0,
) -> Tuple[bool, List[str], str]:
    """Mengambil daftar model langsung dari API provider."""
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        return False, [], f"Provider tidak dikenal: {provider_id}"
    if spec.protocol == "offline":
        return True, list(spec.default_models), "Mode lokal offline siap tanpa endpoint eksternal."

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    resolved_base = (base_url or spec.default_base_url).strip().rstrip("/")

    if spec.requires_api_key and not resolved_key:
        return False, [], f"Isi API key {spec.name} terlebih dahulu."

    try:
        if provider_id == "cloudflare":
            acc_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
            if "/accounts/" in resolved_base and "ACCOUNT_ID" not in resolved_base:
                acc_id = resolved_base.split("/accounts/")[1].split("/")[0]
            if not acc_id:
                return False, list(spec.default_models), "Isi Cloudflare Account ID dulu untuk sinkronisasi model."
            cf_url = f"https://api.cloudflare.com/client/v4/accounts/{acc_id}/ai/models/search?task=Text%20Generation&per_page=50"
            cf_resp = requests.get(cf_url, headers={"Authorization": f"Bearer {resolved_key}"}, timeout=timeout)
            if cf_resp.status_code != 200:
                return False, [], _format_http_error(spec.name, cf_resp.status_code, cf_resp.text)
            cf_items = cf_resp.json().get("result", [])
            models = sorted({str(m["name"]) for m in cf_items if isinstance(m, dict) and m.get("name")})
            return (True, models, f"{len(models)} model Cloudflare dimuat.") if models else (False, [], "Daftar model Cloudflare kosong.")

        if spec.protocol == "ollama":
            resp = requests.get(f"{resolved_base}/api/tags", timeout=timeout)
            if resp.status_code != 200:
                return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
            models = [m["name"] for m in resp.json().get("models", []) if "name" in m]
            return (True, sorted(models), f"{len(models)} model lokal ditemukan.") if models else (False, [], "Belum ada model di Ollama.")

        if spec.protocol == "gemini":
            resp = requests.get(f"{resolved_base}/models", params={"key": resolved_key}, timeout=timeout)
            if resp.status_code != 200:
                return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
            models = [
                str(item.get("name", "")).replace("models/", "")
                for item in resp.json().get("models", [])
                if "generateContent" in item.get("supportedGenerationMethods", []) and item.get("name")
            ]
            return (True, sorted(models, reverse=True), f"{len(models)} model Gemini dimuat.") if models else (False, [], "Daftar model Gemini kosong.")

        if spec.protocol == "anthropic":
            headers = {"x-api-key": resolved_key, "anthropic-version": "2023-06-01"}
            resp = requests.get(f"{resolved_base}/models", headers=headers, timeout=timeout)
            if resp.status_code != 200:
                return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
            models = [str(m["id"]) for m in resp.json().get("data", []) if "id" in m]
            return (True, models, f"{len(models)} model Claude dimuat.") if models else (False, [], "Daftar model Claude kosong.")

        headers: Dict[str, str] = {}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"
        resp = requests.get(f"{resolved_base}/models", headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
        raw_items = resp.json().get("data", [])
        models = sorted({str(m["id"]) for m in raw_items if isinstance(m, dict) and m.get("id")})
        return (True, models, f"{len(models)} model dimuat dari {spec.name}.") if models else (False, [], f"Tidak ada model di {spec.name}.")
    except requests.exceptions.ConnectionError:
        return False, [], f"Tidak dapat terhubung ke {resolved_base}."
    except requests.exceptions.Timeout:
        return False, [], f"Waktu tunggu {spec.name} habis."
    except Exception as exc:
        return False, [], f"Gagal memuat model: {exc}"


def _compute_last_10m_summary(recent_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not recent_list:
        return {}
    parsed_rows: List[Tuple[datetime, Dict[str, Any]]] = []
    for row in recent_list:
        try:
            dt = datetime.fromisoformat(str(row.get("timestamp", "")))
            parsed_rows.append((dt, row))
        except ValueError:
            continue

    if not parsed_rows:
        return {}

    latest_dt = parsed_rows[-1][0]
    in_10m = [r for dt, r in parsed_rows if (latest_dt - dt).total_seconds() <= 600]
    if not in_10m:
        in_10m = [parsed_rows[-1][1]]

    temps = [float(r["temperature_c"]) for r in in_10m]
    hums = [float(r["humidity_pct"]) for r in in_10m]
    gases = [float(r["gas_adc"]) for r in in_10m]
    danger_or_siaga = sum(
        1 for r in in_10m if str(r.get("predicted_label", "")).lower() in ("siaga", "bahaya")
    )
    return {
        "samples": len(in_10m),
        "temp_min_avg_max_c": [round(min(temps), 1), round(sum(temps) / len(temps), 1), round(max(temps), 1)],
        "hum_min_avg_max_pct": [round(min(hums), 1), round(sum(hums) / len(hums), 1), round(max(hums), 1)],
        "gas_min_avg_max_adc": [int(round(min(gases))), int(round(sum(gases) / len(gases))), int(round(max(gases)))],
        "siaga_or_bahaya_count": danger_or_siaga,
    }


def build_telemetry_context(
    *,
    latest_reading: Optional[Dict[str, Any]],
    recent_readings: Optional[List[Dict[str, Any]]],
    history_summary: Dict[str, Any],
    model_meta: Dict[str, Any],
    connection_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Menyusun konteks multi-modal lengkap (sensor tabular, vision kamera, kesehatan sensor, tren 10 menit)."""
    eval_metrics = model_meta.get("evaluation") or {}
    model_summary = (
        {
            "loaded": True,
            "filename": model_meta.get("filename"),
            "algorithm": model_meta.get("algorithm"),
            "accuracy": eval_metrics.get("accuracy"),
            "feature_importances": model_meta.get("feature_importances", {}),
        }
        if model_meta
        else {"loaded": False}
    )

    sensor_health = connection_info.get("sensor_health") or {
        "dht11": "Terhubung" if latest_reading and latest_reading.get("humidity_pct") not in (None, 0) else "Periksa DHT11",
        "mq2": "Terhubung" if latest_reading and latest_reading.get("gas_adc") is not None else "Menunggu",
        "camera_vision": "Terputus / Off",
    }
    inference_mode = connection_info.get("inference_mode") or (
        "Full Tabular ML" if model_summary.get("loaded") else "Menunggu Model"
    )
    latency_ms = connection_info.get("latency_ms")

    lv = connection_info.get("latest_vision")
    vision_summary = None
    if lv is not None:
        vision_summary = {
            "camera_ok": getattr(lv, "camera_ok", False),
            "status_label": getattr(lv, "status_label", "-"),
            "fire_conf": getattr(lv, "fire_conf", 0.0),
            "smoke_conf": getattr(lv, "smoke_conf", 0.0),
            "backend": getattr(lv, "backend", "-"),
            "latency_ms": getattr(lv, "latency_ms", 0.0),
            "error": getattr(lv, "error", None),
        }

    recent_list = recent_readings or []
    if not latest_reading and not recent_list and not (vision_summary and vision_summary.get("camera_ok")):
        return {
            "data_available": False,
            "notice": "Belum ada data sensor masuk. Katakan secara jujur bahwa data sensor belum tersedia.",
            "ml_model": model_summary,
            "sensor_health": sensor_health,
            "vision_camera": vision_summary,
            "inference_mode": inference_mode,
            "connection": {
                "mqtt": connection_info.get("mqtt_status"),
                "serial": connection_info.get("serial_status"),
            },
            "recent_readings": [],
            "history_summary": history_summary,
        }

    trend: Dict[str, Any] = {}
    if len(recent_list) >= 2:
        first_r, last_r = recent_list[0], recent_list[-1]
        temp_delta = round(float(last_r["temperature_c"]) - float(first_r["temperature_c"]), 2)
        hum_delta = round(float(last_r["humidity_pct"]) - float(first_r["humidity_pct"]), 2)
        gas_delta = round(float(last_r["gas_adc"]) - float(first_r["gas_adc"]), 1)

        temp_rate_per_min = None
        gas_rate_per_min = None
        try:
            dt1 = datetime.fromisoformat(str(first_r["timestamp"]))
            dt2 = datetime.fromisoformat(str(last_r["timestamp"]))
            mins = (dt2 - dt1).total_seconds() / 60.0
            if mins > 0.05:
                temp_rate_per_min = round(temp_delta / mins, 2)
                gas_rate_per_min = round(gas_delta / mins, 1)
        except ValueError:
            pass

        trend = {
            "window": len(recent_list),
            "temp_delta_c": temp_delta,
            "humidity_delta_pct": hum_delta,
            "gas_delta_adc": gas_delta,
            "temp_rate_c_per_min": temp_rate_per_min,
            "gas_rate_adc_per_min": gas_rate_per_min,
        }

    cls_id = latest_reading.get("predicted_class") if latest_reading else None
    is_waiting = bool(connection_info.get("is_waiting", False))
    spec = ALERT_CLASSES.get(int(cls_id)) if cls_id is not None else None

    if spec is None or is_waiting:
        actuator_state = {
            "status": WAITING_STATUS["name"],
            "led": WAITING_STATUS["led_state"],
            "buzzer": WAITING_STATUS["buzzer_state"],
        }
    else:
        actuator_state = {
            "status": spec.name,
            "cmd": spec.pred_command,
            "led": spec.led_state,
            "buzzer": spec.buzzer_state,
        }

    return {
        "data_available": True,
        "latest_reading": {
            "timestamp": latest_reading.get("timestamp"),
            "source": latest_reading.get("source"),
            "age_sec": round(float(connection_info["age_sec"]), 1) if connection_info.get("age_sec") is not None else None,
            "is_stale": is_waiting,
            "temperature_c": latest_reading.get("temperature_c"),
            "humidity_pct": latest_reading.get("humidity_pct"),
            "gas_adc": latest_reading.get("gas_adc"),
        }
        if latest_reading
        else None,
        "ml_prediction": {
            "class_id": cls_id,
            "label": latest_reading.get("predicted_label") if latest_reading else None,
            "confidence": latest_reading.get("confidence") if latest_reading else None,
            "probabilities": latest_reading.get("probabilities", {}) if latest_reading else {},
            "pred_command": latest_reading.get("pred_command") if latest_reading else None,
            "inference_mode": inference_mode,
            "latency_ms": latency_ms,
            "model": model_summary,
        },
        "sensor_health": sensor_health,
        "vision_camera": vision_summary,
        "actuator_state": actuator_state,
        "connection": {
            "mqtt": connection_info.get("mqtt_status"),
            "serial": connection_info.get("serial_status"),
        },
        "recent_trend": trend,
        "last_10_minutes_summary": _compute_last_10m_summary(recent_list),
        "recent_readings": recent_list,
        "history_summary": history_summary,
    }


def _detect_intent_framework(question: str) -> str:
    """Memilih kerangka analisis cerdas (A: Telemetri, B: Darurat/P3K, C: Hardware/Sensor Putus)."""
    q = (question or "").lower()

    emergency_kw = (
        "p3k", "luka bakar", "sesak", "pingsan", "rjp", "cpr", "kebakaran",
        "evakuasi", "apar", "pertolongan", "asap pekat", "korban",
    )
    if any(kw in q for kw in emergency_kw):
        return (
            "KERANGKA JAWABAN B (DARURAT & P3K):\n"
            "1. Konteks Kondisi Lapangan Saat Ini (kutip status & angka sensor aktual bila ada).\n"
            "2. Langkah Penanganan Prioritas (bernomor, jelas, dan akurat secara medis).\n"
            "3. Hal yang Dilarang dan Kesalahan Umum.\n"
            "4. Tanda Bahaya Kritis & Kontak Darurat (Damkar 113, Polisi 110, RS/Ambulans 119, BPBD/Darurat 112)."
        )

    hw_kw = (
        "putus", "terputus", "degraded", "fallback", "sensor", "dht", "mq-2", "mq2",
        "kamera", "esp32", "pin", "wiring", "oled", "led", "buzzer", "mqtt", "serial",
        "latensi", "delay", "0%", "nan", "error", "hardware",
    )
    if any(kw in q for kw in hw_kw):
        return (
            "KERANGKA JAWABAN C (DIAGNOSTIK HARDWARE & SENSOR TERPUTUS):\n"
            "1. Status Koneksi, Kesehatan Sensor (DHT11/MQ-2/Kamera) & Mode Inferensi Saat Ini.\n"
            "2. Pemetaan Pin Terkait (DHT11=GPIO33, MQ-2 AO=GPIO34, LED H/K/M=23/19/18, Buzzer=26, OLED=21/22).\n"
            "3. Analisis Penyebab Teknis & Langkah Pengecekan Lapangan."
        )

    return (
        "KERANGKA JAWABAN A (ANALISIS TELEMETRI & KEPUTUSAN AI):\n"
        "1. Ringkasan Kondisi Terkini (waktu, suhu, kelembapan, gas ADC, kamera, status AI, aktuator).\n"
        "2. Analisis Tren 10 Menit & Laju Perubahan (delta suhu/gas & potensi anomali).\n"
        "3. Interpretasi Keputusan Model ML & Vision (probabilitas 4 kelas & bobot fitur).\n"
        "4. Rekomendasi Operasional & Mitigasi Lapangan (kelayakan patroli, APD, eskalasi).\n"
        "5. Catatan Keselamatan."
    )


def build_system_prompt(
    context_payload: Dict[str, Any],
    *,
    user_question: str = "",
    response_style: str = "Seimbang",
) -> str:
    """Menyusun system prompt cerdas dengan Smart Intent Routing dan anti-halusinasi ketat."""
    style_cfg = RESPONSE_STYLES.get(response_style, RESPONSE_STYLES["Seimbang"])
    framework = _detect_intent_framework(user_question)
    pin_ref = ", ".join(f"{p['komponen']}={p['pin']}" for p in HARDWARE_PINOUT[:8])

    if not context_payload.get("data_available"):
        return (
            "Anda adalah Asisten AI Operasional & Keselamatan Kebakaran Hutan Navya Satya (ESP32 + DHT11 + MQ-2 + Kamera Vision + Model ML).\n"
            "ATURAN WAJIB:\n"
            "1. Gunakan HANYA data aktual; saat ini belum ada data sensor masuk. Nyatakan secara jujur bila ditanya nilai sensor dan DILARANG mengarang angka.\n"
            "2. Bahasa Indonesia baku, rapi, bernomor, tanpa emoji. " + style_cfg["instruction"] + "\n"
            "3. Referensi hardware: " + pin_ref + ".\n\n"
            f"STATUS KONEKSI & KESEHATAN SENSOR: {json.dumps(context_payload.get('sensor_health', {}), ensure_ascii=False)} | "
            f"Koneksi={json.dumps(context_payload.get('connection', {}), ensure_ascii=False)}\n\n"
            + framework
        )

    lr = context_payload.get("latest_reading") or {}
    mp = context_payload.get("ml_prediction") or {}
    act = context_payload.get("actuator_state") or {}
    sh = context_payload.get("sensor_health") or {}
    vis = context_payload.get("vision_camera")
    conn = context_payload.get("connection") or {}
    tr = context_payload.get("recent_trend") or {}
    s10 = context_payload.get("last_10_minutes_summary") or {}
    hs = context_payload.get("history_summary") or {}

    csv_lines = ["waktu,suhu_C,kelembapan_pct,gas_adc,status,conf"]
    for row in context_payload.get("recent_readings", []):
        ts_short = str(row.get("timestamp", ""))[-8:]
        csv_lines.append(
            f"{ts_short},{row.get('temperature_c')},{row.get('humidity_pct')},{row.get('gas_adc')},"
            f"{row.get('predicted_label') or '-'},{row.get('confidence') if row.get('confidence') is not None else '-'}"
        )
    recent_csv = "\n".join(csv_lines)

    return (
        "Anda adalah Asisten AI Cerdas Navya Satya (Sistem Deteksi Dini Karhutla Stage 4: ESP32 + DHT11 + MQ-2 3.3V ADC 0-4095 + Kamera + ML Scikit-learn).\n"
        "ATURAN WAJIB:\n"
        "1. Gunakan HANYA angka dari blok DATA AKTUAL di bawah. DILARANG keras mengarang angka sensor, probabilitas, atau metrik.\n"
        "2. Jika data berumur >10 detik (stale=True), tegaskan bahwa ESP32 masuk mode MENUNGGU dan data perlu diperiksa.\n"
        "3. Bahasa Indonesia baku, terstruktur rapi, tanpa emoji. " + style_cfg["instruction"] + "\n"
        "4. Cantumkan catatan bahwa AI hanya pendukung keputusan, bukan pengganti sistem keselamatan resmi.\n"
        f"5. Referensi pinout ESP32: {pin_ref}.\n\n"
        + framework
        + "\n\n=== DATA AKTUAL SISTEM ===\n"
        f"PEMBACAAN TERBARU: waktu={lr.get('timestamp')} ({lr.get('source')}, umur={lr.get('age_sec')}d, stale={lr.get('is_stale')}), "
        f"suhu={lr.get('temperature_c')}°C, kelembapan={lr.get('humidity_pct')}%, gas={lr.get('gas_adc')} ADC\n"
        f"KESEHATAN SENSOR: {json.dumps(sh, ensure_ascii=False)} | KAMERA VISION: {json.dumps(vis, ensure_ascii=False)} | KONEKSI: {json.dumps(conn, ensure_ascii=False)}\n"
        f"PREDIKSI ML: label={mp.get('label')} (kelas={mp.get('class_id')}, conf={mp.get('confidence')}, "
        f"prob={json.dumps(mp.get('probabilities', {}), ensure_ascii=False)}, cmd={mp.get('pred_command')}, "
        f"mode={mp.get('inference_mode')}, latency_ms={mp.get('latency_ms')}, model={json.dumps(mp.get('model', {}), ensure_ascii=False)})\n"
        f"AKTUATOR: {json.dumps(act, ensure_ascii=False)}\n"
        f"TREN ({tr.get('window', 0)} sampel): delta_suhu={tr.get('temp_delta_c')}°C ({tr.get('temp_rate_c_per_min')} °C/mnt), "
        f"delta_kelembapan={tr.get('humidity_delta_pct')}%, delta_gas={tr.get('gas_delta_adc')} ADC ({tr.get('gas_rate_adc_per_min')} ADC/mnt)\n"
        f"RINGKASAN 10 MENIT TERAKHIR: {json.dumps(s10, ensure_ascii=False)}\n"
        f"RINGKASAN HISTORI ({hs.get('count', 0)} data): suhu={hs.get('temperature_c')}, "
        f"kelembapan={hs.get('humidity_pct')}, gas={hs.get('gas_adc')}, distribusi={hs.get('class_distribution')}\n"
        f"DERET DATA TERAKHIR:\n{recent_csv}"
    )


def build_auto_briefing_prompt() -> str:
    return (
        "Buat ringkasan eksekutif (Auto-Briefing) kondisi sistem saat ini: evaluasi pembacaan sensor terbaru, "
        "kesehatan sensor dan kamera, tren 10 menit terakhir, interpretasi keputusan model ML, dan rekomendasi tindakan tim lapangan."
    )


def generate_offline_assistant_reply(user_query: str, context_payload: Dict[str, Any]) -> str:
    """Mesin analisis cadangan lokal (100% offline tanpa internet/API key)."""
    q = (user_query or "").strip().lower()
    data_ok = bool(context_payload.get("data_available"))
    lr = context_payload.get("latest_reading") or {}
    mp = context_payload.get("ml_prediction") or {}
    tr = context_payload.get("recent_trend") or {}
    sh = context_payload.get("sensor_health") or {}

    matched = []
    for entry in FIRST_AID_KB:
        score = sum(2 for kw in entry["keywords"] if kw in q)
        if score > 0:
            matched.append((score, entry))
    matched.sort(key=lambda x: x[0], reverse=True)

    if data_ok and lr:
        conf_pct = f"{float(mp.get('confidence') or 0) * 100:.1f}%" if mp.get("confidence") is not None else "-"
        t_val = lr.get("temperature_c") if lr.get("temperature_c") is not None else "Putus"
        h_val = lr.get("humidity_pct") if lr.get("humidity_pct") is not None else "Putus"
        g_val = lr.get("gas_adc") if lr.get("gas_adc") is not None else "Putus"
        header = (
            f"**Ringkasan Sensor Terkini ({lr.get('timestamp', '-')})**\n"
            f"- Status Model ML: **{mp.get('label') or 'Belum diklasifikasi'}** (Confidence {conf_pct} | Mode: {mp.get('inference_mode', '-')})\n"
            f"- Suhu: **{t_val} °C** | Kelembapan: **{h_val}%** | Gas MQ-2: **{g_val} ADC**\n"
            f"- Kesehatan Sensor: DHT11 = {sh.get('dht11', '-')}, MQ-2 = {sh.get('mq2', '-')}, Kamera = {sh.get('camera_vision', '-')}\n"
        )
        if tr:
            header += (
                f"- Tren {tr.get('window', 0)} sampel: ΔSuhu **{tr.get('temp_delta_c')}°C**, "
                f"ΔKelembapan **{tr.get('humidity_delta_pct')}%**, ΔGas **{tr.get('gas_delta_adc')} ADC**\n"
            )
    else:
        header = "**Status Sensor:** Data sensor real-time belum tersedia.\n"

    if matched:
        top = matched[0][1]
        steps_txt = "\n".join(top["steps"])
        return (
            f"{header}\n"
            f"**{top['title']}**\n"
            f"{steps_txt}\n\n"
            "**Kontak Darurat:** Damkar **113** | Polisi **110** | RS/Ambulans **119** | BPBD/Darurat **112**.\n\n"
            "*Catatan: Analisis mode offline bersifat pendukung keputusan dan bukan pengganti sistem keselamatan resmi.*"
        )

    if not data_ok:
        return (
            f"{header}\n"
            "Nyalakan mode **Simulasi** atau hubungkan **ESP32 via MQTT/Serial** di sidebar untuk membaca data sensor."
        )

    cls_id = mp.get("class_id")
    if cls_id == 3:
        saran = "Status **Bahaya (Kelas 3)**. Segera hubungi Damkar (**113**) dan BPBD/Darurat (**112**), lalu evakuasi melawan arah angin."
    elif cls_id == 2:
        saran = "Status **Siaga (Kelas 2)**. Verifikasi lokasi dengan APD lengkap, siagakan APAR/air, dan koordinasikan tim pemadam."
    elif cls_id == 1:
        saran = "Status **Waspada (Kelas 1)**. Pantau terus tren suhu dan MQ-2 dalam 5–10 menit ke depan."
    else:
        saran = "Status **Aman (Kelas 0)**. Parameter berada pada batas normal; lanjutkan pemantauan berkala."

    return f"{header}\n**Rekomendasi:** {saran}\n\n*Catatan: Analisis mode offline bukan pengganti sistem keselamatan resmi.*"


def _format_http_error(provider_name: str, status_code: int, body_text: str) -> str:
    snippet = body_text.strip().replace("\n", " ")[:180]
    if status_code in (401, 403):
        return f"Autentikasi {provider_name} gagal (HTTP {status_code}). Periksa API key."
    if status_code == 404:
        return f"Endpoint/model {provider_name} tidak ditemukan (HTTP 404). {snippet}"
    if status_code == 429:
        return f"Kuota {provider_name} terlampaui (HTTP 429)."
    if status_code == 503:
        return f"Server {provider_name} sibuk sementara (HTTP 503)."
    return f"Gagal menghubungi {provider_name} (HTTP {status_code}): {snippet}"


def _clean_model_output(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def _is_reasoning_model(model: str) -> bool:
    lower = model.lower()
    return any(tag in lower for tag in ("r1", "reasoner", "qwen3", "gpt-oss", "o1", "o3", "o4", "thinking"))


def _resolve_max_tokens(model: str, response_style: str = "Seimbang") -> int:
    base = RESPONSE_STYLES.get(response_style, RESPONSE_STYLES["Seimbang"])["max_tokens"]
    return max(base, 2200) if _is_reasoning_model(model) else base


def _stream_single_provider(
    *,
    provider_id: str,
    model: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    context_payload: Optional[Dict[str, Any]],
    api_key: str,
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
) -> Iterator[str]:
    spec = PROVIDERS.get(provider_id)
    last_user_msg = messages[-1]["content"] if messages else ""
    if spec is None:
        raise RuntimeError(f"Provider tidak dikenal: {provider_id}")
    if spec.protocol == "offline":
        yield generate_offline_assistant_reply(last_user_msg, context_payload or {})
        return

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    if spec.requires_api_key and not resolved_key:
        raise RuntimeError(f"API key {spec.name} ({spec.env_key}) belum diisi.")

    resolved_base = (base_url or spec.default_base_url).strip().rstrip("/")
    resolved_model = model.strip() or spec.default_models[0]

    if provider_id == "cloudflare" and "ACCOUNT_ID" in resolved_base:
        raise RuntimeError("Cloudflare Account ID belum diisi. Isi CLOUDFLARE_ACCOUNT_ID di .env atau di panel Pengaturan AI.")

    if spec.protocol == "gemini":
        yield from _stream_gemini(resolved_base, resolved_model, resolved_key, system_prompt, messages, temperature, max_tokens)
        return
    if spec.protocol == "anthropic":
        yield from _stream_anthropic(resolved_base, resolved_model, resolved_key, system_prompt, messages, temperature, max_tokens)
        return
    if spec.protocol == "ollama":
        yield from _stream_ollama(resolved_base, resolved_model, system_prompt, messages, temperature, max_tokens)
        return

    yield from _stream_openai_compat(
        spec.name,
        resolved_base,
        resolved_model,
        resolved_key,
        system_prompt,
        messages,
        temperature,
        max_tokens,
        extra_headers={"HTTP-Referer": "https://navya-satya.local", "X-Title": "Navya Satya"}
        if provider_id == "openrouter"
        else None,
    )


def stream_with_smart_failover(
    *,
    primary_provider_id: str,
    primary_model: str,
    primary_api_key: str = "",
    primary_base_url: Optional[str] = None,
    fallback_provider_id: Optional[str] = "offline",
    fallback_model: Optional[str] = None,
    fallback_api_key: str = "",
    messages: List[Dict[str, str]],
    system_prompt: str,
    context_payload: Optional[Dict[str, Any]] = None,
    temperature: float = 0.25,
    response_style: str = "Seimbang",
) -> Iterator[str]:
    """Streaming cerdas: coba provider utama (Cloudflare), otomatis alihkan ke cadangan bila gagal."""
    max_tokens = _resolve_max_tokens(primary_model, response_style)
    last_user_msg = messages[-1]["content"] if messages else ""

    emitted_primary = False
    try:
        for chunk in _stream_single_provider(
            provider_id=primary_provider_id,
            model=primary_model,
            messages=messages,
            system_prompt=system_prompt,
            context_payload=context_payload,
            api_key=primary_api_key,
            base_url=primary_base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            emitted_primary = True
            yield chunk
        if emitted_primary:
            return
    except Exception as primary_err:
        if not fallback_provider_id or fallback_provider_id == primary_provider_id:
            yield f"Gagal menghubungi {PROVIDERS[primary_provider_id].name}: {primary_err}"
            return

        fb_spec = PROVIDERS.get(fallback_provider_id)
        if fb_spec is None:
            yield f"Gagal menghubungi {PROVIDERS[primary_provider_id].name}: {primary_err}"
            return

        fb_model = (fallback_model or fb_spec.default_models[0]).strip()
        yield f"> *Info: {PROVIDERS[primary_provider_id].name} kendala ({primary_err}) — dialihkan ke **{fb_spec.name}**.*\n\n"
        try:
            for fb_chunk in _stream_single_provider(
                provider_id=fallback_provider_id,
                model=fb_model,
                messages=messages,
                system_prompt=system_prompt,
                context_payload=context_payload,
                api_key=fallback_api_key,
                base_url=None,
                temperature=temperature,
                max_tokens=_resolve_max_tokens(fb_model, response_style),
            ):
                yield fb_chunk
            return
        except Exception as fb_err:
            yield (
                f"\n> *Cadangan {fb_spec.name} juga kendala ({fb_err}) — menampilkan analisis offline.*\n\n"
                + generate_offline_assistant_reply(last_user_msg, context_payload or {})
            )


def _stream_gemini(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> Iterator[str]:
    clean_model = model.replace("models/", "")
    url = f"{base_url}/models/{clean_model}:streamGenerateContent"
    contents = [
        {"role": "model" if msg["role"] == "assistant" else "user", "parts": [{"text": msg["content"]}]}
        for msg in messages
    ]
    gen_cfg: Dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if "2.5-flash" in clean_model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    with requests.post(
        url,
        params={"key": api_key, "alt": "sse"},
        json=payload,
        timeout=(12, 75),
        stream=True,
    ) as resp:
        if resp.status_code != 200:
            raise RuntimeError(_format_http_error("Google Gemini", resp.status_code, resp.text))
        emitted = False
        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            for cand in chunk.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    if part.get("thought"):
                        continue
                    piece = part.get("text", "")
                    if piece:
                        emitted = True
                        yield piece
        if not emitted:
            raise RuntimeError("Google Gemini tidak mengembalikan teks jawaban.")


def _stream_anthropic(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> Iterator[str]:
    url = f"{base_url}/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    clean_msgs = [
        {"role": "assistant" if m["role"] == "assistant" else "user", "content": m["content"]}
        for m in messages
    ]
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system_prompt,
        "messages": clean_msgs,
        "stream": True,
    }
    with requests.post(url, headers=headers, json=payload, timeout=(12, 75), stream=True) as resp:
        if resp.status_code != 200:
            raise RuntimeError(_format_http_error("Anthropic Claude", resp.status_code, resp.text))
        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                evt = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if evt.get("type") == "content_block_delta":
                delta = evt.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield delta["text"]


def _stream_openai_compat(
    provider_name: str,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Iterator[str]:
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    chat_msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    payload: Dict[str, Any] = {
        "model": model,
        "messages": chat_msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    with requests.post(url, headers=headers, json=payload, timeout=(12, 90), stream=True) as resp:
        if resp.status_code != 200:
            raise RuntimeError(_format_http_error(provider_name, resp.status_code, resp.text))

        in_think = False
        buffer = ""
        emitted_any = False

        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if not piece:
                continue

            buffer += piece
            while True:
                if in_think:
                    end_idx = buffer.lower().find("</think>")
                    if end_idx == -1:
                        if len(buffer) > 10:
                            buffer = buffer[-10:]
                        break
                    buffer = buffer[end_idx + 8 :]
                    in_think = False
                else:
                    start_idx = buffer.lower().find("<think>")
                    if start_idx != -1:
                        if start_idx > 0:
                            out = buffer[:start_idx]
                            emitted_any = True
                            yield out
                        buffer = buffer[start_idx + 7 :]
                        in_think = True
                    else:
                        if len(buffer) > 7:
                            out = buffer[:-7]
                            buffer = buffer[-7:]
                            emitted_any = True
                            yield out
                        break

        if not in_think and buffer:
            emitted_any = True
            yield buffer

        if not emitted_any:
            raise RuntimeError(f"Model {model} tidak menghasilkan teks jawaban akhir.")


def _stream_ollama(
    base_url: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> Iterator[str]:
    url = f"{base_url}/api/chat"
    chat_msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    payload = {
        "model": model,
        "messages": chat_msgs,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    with requests.post(url, json=payload, timeout=(10, 90), stream=True) as resp:
        if resp.status_code != 200:
            raise RuntimeError(_format_http_error("Ollama", resp.status_code, resp.text))
        in_think = False
        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            try:
                obj = json.loads(raw_line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            piece = obj.get("message", {}).get("content", "")
            if not piece:
                continue
            if "<think>" in piece.lower():
                in_think = True
                continue
            if "</think>" in piece.lower():
                in_think = False
                continue
            if not in_think:
                yield piece


def test_provider_connection(
    *,
    provider_id: str,
    model: str,
    api_key: str = "",
    base_url: Optional[str] = None,
) -> Tuple[bool, str]:
    """Menguji konektivitas provider LLM dengan permintaan ping ringan."""
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        return False, "Provider tidak dikenal."
    if spec.protocol == "offline":
        return True, "Mode Lokal Offline siap tanpa koneksi internet."

    try:
        chunks = list(
            _stream_single_provider(
                provider_id=provider_id,
                model=model,
                messages=[{"role": "user", "content": "Balas tepat satu kata: OK"}],
                system_prompt="Balas tepat satu kata: OK",
                context_payload=None,
                api_key=api_key,
                base_url=base_url,
                temperature=0.0,
                max_tokens=32,
            )
        )
        reply = _clean_model_output("".join(chunks))
        if reply:
            return True, f"Terhubung ke {spec.name} ({model})."
        return False, f"Respons {spec.name} kosong."
    except Exception as exc:
        return False, str(exc)