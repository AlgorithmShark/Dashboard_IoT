"""Tampilan Asisten AI Cerdas Stage 4 — Cloudflare Workers AI Utama + Multi-Provider Failover."""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.config import EMERGENCY_CONTACTS, build_emergency_report_text
from src.database import fetch_latest_telemetry, fetch_recent_telemetry, get_telemetry_summary
from src.iot_client import IoTBridge
from src.llm_providers import (
    PROVIDERS,
    RESPONSE_STYLES,
    build_auto_briefing_prompt,
    build_system_prompt,
    build_telemetry_context,
    fetch_provider_models,
    get_env_api_key,
    stream_with_smart_failover,
    test_provider_connection,
)
from src.styles import ICONS, render_html, render_page_header, status_pill

TELEMETRY_PROMPTS = [
    ("Auto-Briefing Situasi", build_auto_briefing_prompt()),
    ("Alasan Status AI", "Jelaskan alasan model ML memprediksi label saat ini berdasarkan nilai sensor dan probabilitas 4 kelas."),
    ("Cek Sensor Putus & Pin", "Periksa status kesehatan sensor (DHT11, MQ-2, Kamera), apakah ada sensor terputus atau mode fallback aktif?"),
    ("Saran Patroli & Eskalasi", "Evaluasi apakah kondisi saat ini aman untuk tim patroli atau perlu eskalasi pemadaman."),
]

EMERGENCY_PROMPTS = [
    ("Prosedur Kebakaran", "Jelaskan langkah darurat RACE dan penggunaan APAR (PASS) saat terjadi kebakaran hutan."),
    ("P3K Luka Bakar", "Bagaimana pertolongan pertama yang benar dan larangan pada luka bakar akibat api?"),
    ("Sesak Napas & Asap", "Apa tindakan P3K untuk korban yang menghirup asap pekat dan mengalami sesak napas?"),
    ("Korban Pingsan / RJP", "Langkah pertolongan pertama korban pingsan atau henti napas (RJP/CPR) di lokasi kebakaran."),
]


def _init_assistant_state() -> None:
    st.session_state.setdefault("ai_messages", [])
    st.session_state.setdefault("ai_provider_id", "cloudflare")
    st.session_state.setdefault(
        "ai_fallback_id",
        "nvidia" if get_env_api_key("nvidia") else ("gemini" if get_env_api_key("gemini") else "offline"),
    )
    st.session_state.setdefault("ai_api_keys", {})
    st.session_state.setdefault("ai_base_urls", {})
    st.session_state.setdefault("ai_models", {})
    st.session_state.setdefault("ai_discovered_models", {})
    st.session_state.setdefault("ai_context_window", 20)
    st.session_state.setdefault("ai_response_style", "Seimbang")
    st.session_state.setdefault("ai_conn_feedback", None)
    st.session_state.setdefault("ai_sync_feedback", None)


def _format_recent_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    rows: List[Dict[str, Any]] = []
    for r in df.itertuples(index=False):
        rows.append(
            {
                "timestamp": str(r.timestamp),
                "source": str(r.source),
                "temperature_c": round(float(r.temperature_c), 2),
                "humidity_pct": round(float(r.humidity_pct), 2),
                "gas_adc": round(float(r.gas_adc), 1),
                "predicted_label": str(r.predicted_label) if pd.notna(r.predicted_label) else None,
                "confidence": round(float(r.confidence), 4) if pd.notna(r.confidence) else None,
            }
        )
    return rows


def render_assistant_view(bridge: IoTBridge) -> None:
    _init_assistant_state()
    snap = bridge.get_snapshot()

    ctx_window = int(st.session_state["ai_context_window"])
    recent_df = fetch_recent_telemetry(limit=ctx_window)
    recent_rows = _format_recent_rows(recent_df)

    latest_dict = None
    if snap["latest"] is not None:
        lr = snap["latest"]
        pred = lr.prediction
        latest_dict = {
            "timestamp": lr.timestamp,
            "source": lr.source,
            "temperature_c": lr.temperature_c,
            "humidity_pct": lr.humidity_pct,
            "gas_adc": lr.gas_adc,
            "predicted_class": pred.class_id if pred else None,
            "predicted_label": pred.label if pred else None,
            "confidence": pred.confidence if pred else None,
            "probabilities": pred.probabilities if pred else {},
            "pred_command": pred.pred_command if pred else None,
        }
    else:
        latest_dict = fetch_latest_telemetry()

    history_summary = get_telemetry_summary(limit=100)
    context_payload = build_telemetry_context(
        latest_reading=latest_dict,
        recent_readings=recent_rows,
        history_summary=history_summary,
        model_meta=snap["model_meta"],
        connection_info=snap,
    )

    active_pid = st.session_state["ai_provider_id"]
    if active_pid not in PROVIDERS:
        active_pid = "cloudflare"
        st.session_state["ai_provider_id"] = active_pid
    active_spec = PROVIDERS[active_pid]

    data_count_pill = status_pill(
        f"{len(recent_rows)} sampel konteks",
        "#10B981" if recent_rows else "#94A3B8",
        mono=True,
    )
    render_page_header(
        title=f"Asisten AI ({active_spec.name})",
        subtitle="Copilot analisis sensor, deteksi sensor terputus, kamera vision, dan failover multi-AI",
        pills_html=f"{status_pill(active_spec.name, '#10B981')}{data_count_pill}",
    )

    col_cfg, col_chat = st.columns([0.94, 1.96], gap="large")

    # ---------------- PANEL PENGATURAN AI & FAILOVER ----------------
    with col_cfg:
        with st.container(border=True):
            render_html(
                f"""
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Pengaturan AI</span>
                    <span class="ns-panel-meta">{active_spec.id.upper()}</span>
                </div>
                """
            )

            provider_ids = list(PROVIDERS.keys())
            selected_pid = st.selectbox(
                "AI Utama",
                options=provider_ids,
                format_func=lambda pid: PROVIDERS[pid].name,
                index=provider_ids.index(active_pid),
                key="ai_provider_select",
            )
            st.session_state["ai_provider_id"] = selected_pid
            spec = PROVIDERS[selected_pid]
            st.caption(spec.note)

            saved_base = st.session_state["ai_base_urls"].get(selected_pid, spec.default_base_url)
            base_url = saved_base
            if selected_pid == "cloudflare":
                env_acc = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
                cf_acc = st.text_input(
                    "Cloudflare Account ID",
                    value=st.session_state.get("cf_account_id", env_acc),
                    key="cf_account_id_input",
                    placeholder="Tempel Account ID Cloudflare (atau isi di .env)",
                )
                st.session_state["cf_account_id"] = cf_acc.strip()
                if cf_acc.strip() and "ACCOUNT_ID" in base_url:
                    base_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_acc.strip()}/ai/v1"

            if selected_pid in ("ollama", "custom"):
                base_url = st.text_input("Base URL", value=saved_base, key=f"base_url_{selected_pid}")
                st.session_state["ai_base_urls"][selected_pid] = base_url
            elif selected_pid != "offline":
                with st.expander("Endpoint lanjutan (atau Worker URL)"):
                    base_url = st.text_input("Base URL", value=base_url, key=f"base_url_{selected_pid}")
                    st.session_state["ai_base_urls"][selected_pid] = base_url

            env_key = get_env_api_key(selected_pid)
            session_key = ""
            if spec.requires_api_key or selected_pid == "custom":
                key_label = "API Key (opsional)" if not spec.requires_api_key else "API Key / Token"
                session_key = st.text_input(
                    key_label,
                    value=st.session_state["ai_api_keys"].get(selected_pid, ""),
                    type="password",
                    key=f"api_key_input_{selected_pid}",
                    placeholder=f"Set {spec.env_key} di .env atau tempel di sini" if spec.env_key else "Opsional",
                )
                st.session_state["ai_api_keys"][selected_pid] = session_key
                if env_key and not session_key:
                    st.info(f"Kunci aktif aman dari .env ({spec.env_key})")

            discovered = st.session_state["ai_discovered_models"].get(selected_pid, [])
            model_options = discovered if discovered else list(spec.default_models)
            saved_model = st.session_state["ai_models"].get(selected_pid, model_options[0])

            if selected_pid == "offline":
                active_model = model_options[0]
            else:
                preset_choice = st.selectbox(
                    "Model",
                    options=model_options + ["Tulis ID model manual..."],
                    index=model_options.index(saved_model) if saved_model in model_options else 0,
                    key=f"model_preset_{selected_pid}",
                )
                if preset_choice == "Tulis ID model manual...":
                    active_model = st.text_input(
                        "ID Model",
                        value=saved_model,
                        key=f"model_custom_{selected_pid}",
                        placeholder="Contoh: @cf/meta/llama-3.3-70b-instruct-fp8-fast",
                    )
                else:
                    active_model = preset_choice
            st.session_state["ai_models"][selected_pid] = active_model

            if selected_pid != "offline":
                if st.button("Sinkronkan Model dari API", width="stretch"):
                    with st.spinner(f"Memuat model {spec.name}..."):
                        ok_m, found_models, sync_msg = fetch_provider_models(
                            selected_pid,
                            api_key=session_key,
                            base_url=base_url,
                        )
                        if ok_m and found_models:
                            st.session_state["ai_discovered_models"][selected_pid] = found_models
                        st.session_state["ai_sync_feedback"] = (ok_m, sync_msg)
                        st.rerun()

                if st.session_state["ai_sync_feedback"] is not None:
                    ok_s, msg_s = st.session_state["ai_sync_feedback"]
                    st.caption(msg_s if ok_s else f"Info: {msg_s}")

            fb_options = ["none", "offline", "nvidia", "gemini", "groq", "ollama", "cloudflare"]
            fb_cur = st.session_state["ai_fallback_id"]
            if fb_cur not in fb_options:
                fb_cur = "offline"
            fb_choice = st.selectbox(
                "AI Cadangan Otomatis (Failover)",
                options=fb_options,
                format_func=lambda fid: "Nonaktif" if fid == "none" else PROVIDERS[fid].name,
                index=fb_options.index(fb_cur),
                key="ai_fallback_select",
                help="Jika AI utama gagal/timeout, sistem otomatis berpindah ke cadangan ini.",
            )
            st.session_state["ai_fallback_id"] = fb_choice

            fb_key = ""
            if fb_choice not in ("none", "offline", "ollama") and fb_choice != selected_pid:
                fb_env = get_env_api_key(fb_choice)
                if fb_env:
                    st.caption(f"Kunci cadangan aktif dari .env ({PROVIDERS[fb_choice].env_key})")
                else:
                    fb_key = st.text_input(
                        f"API Key Cadangan ({PROVIDERS[fb_choice].name})",
                        value=st.session_state["ai_api_keys"].get(fb_choice, ""),
                        type="password",
                        key=f"fb_key_{fb_choice}",
                    )
                    st.session_state["ai_api_keys"][fb_choice] = fb_key

            style_names = list(RESPONSE_STYLES.keys())
            resp_style = st.selectbox(
                "Gaya Jawaban AI",
                options=style_names,
                index=style_names.index(st.session_state["ai_response_style"]),
                key="ai_style_select",
            )
            st.session_state["ai_response_style"] = resp_style

            st.session_state["ai_context_window"] = st.select_slider(
                "Sampel terakhir ke konteks",
                options=[10, 15, 20, 30, 40],
                value=ctx_window,
            )
            temperature = st.slider("Konsistensi (Temperature)", 0.0, 0.8, 0.25, 0.05) if selected_pid != "offline" else 0.0

            btn_test, btn_clear = st.columns(2)
            with btn_test:
                if st.button("Uji Koneksi", type="primary", width="stretch"):
                    with st.spinner(f"Menguji {spec.name}..."):
                        ok, msg = test_provider_connection(
                            provider_id=selected_pid,
                            model=active_model,
                            api_key=session_key,
                            base_url=base_url,
                        )
                        st.session_state["ai_conn_feedback"] = (ok, msg)
            with btn_clear:
                if st.button("Bersihkan Chat", width="stretch"):
                    st.session_state["ai_messages"] = []
                    st.rerun()

            if st.session_state["ai_conn_feedback"] is not None:
                ok, msg = st.session_state["ai_conn_feedback"]
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        render_html(
            """
            <div class="ns-disclaimer">
                <strong>Catatan:</strong> Rekomendasi AI bersifat pendukung keputusan dan bukan pengganti sistem keselamatan resmi atau layanan medis darurat.
            </div>
            """
        )

    # ---------------- PANEL CHATBOT KONTEKSTUAL ----------------
    with col_chat:
        if latest_dict:
            lbl = latest_dict.get("predicted_label") or "—"
            conf = f"{latest_dict['confidence'] * 100:.1f}%" if latest_dict.get("confidence") is not None else "—"
            t_txt = f"{latest_dict['temperature_c']:.1f}°C" if latest_dict.get("temperature_c") is not None else "Putus"
            h_txt = f"{latest_dict['humidity_pct']:.0f}%" if latest_dict.get("humidity_pct") is not None else "Putus"
            g_txt = f"{int(round(latest_dict['gas_adc']))} ADC" if latest_dict.get("gas_adc") is not None else "Putus"
            sh = context_payload.get("sensor_health") or {}
            render_html(
                f"""
                <div style="background:#1E293B;border:1px solid #334155;border-left:4px solid #10B981;border-radius:12px;padding:13px 18px;margin-bottom:14px;">
                    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:0.88rem;">
                        <span style="color:#34D399;font-weight:700;">Konteks Sensor ({len(recent_rows)} sampel · DHT11: {sh.get('dht11', '-')})</span>
                        <span style="font-family:var(--font-mono);color:#F8FAFC;font-size:0.82rem;font-weight:600;">
                            Suhu: {t_txt} · Lembap: {h_txt} · Gas: {g_txt} · {lbl} ({conf})
                        </span>
                    </div>
                </div>
                """
            )
        else:
            render_html(
                """
                <div style="background:#1E293B;border:1px solid #334155;border-left:4px solid #38BDF8;border-radius:12px;padding:13px 18px;margin-bottom:14px;">
                    <div style="font-size:0.88rem;font-weight:600;color:#CBD5E1;">
                        Belum ada data sensor masuk. Hubungkan ESP32 atau jalankan Simulasi di halaman Pemantauan agar AI membaca data langsung.
                    </div>
                </div>
                """
            )

        queued_prompt = None
        st.markdown('<div style="font-size:0.83rem;font-weight:700;color:#34D399;margin-bottom:6px;">Analisis Cerdas &amp; Diagnostik Sensor:</div>', unsafe_allow_html=True)
        tp_cols = st.columns(len(TELEMETRY_PROMPTS))
        for idx, (label, prompt) in enumerate(TELEMETRY_PROMPTS):
            with tp_cols[idx]:
                if st.button(label, key=f"tp_btn_{idx}", type="primary" if idx == 0 else "secondary", width="stretch"):
                    queued_prompt = prompt

        st.markdown('<div style="font-size:0.83rem;font-weight:700;color:#CBD5E1;margin-top:8px;margin-bottom:6px;">Prosedur Darurat &amp; P3K Karhutla:</div>', unsafe_allow_html=True)
        ep_cols = st.columns(len(EMERGENCY_PROMPTS))
        for idx, (label, prompt) in enumerate(EMERGENCY_PROMPTS):
            with ep_cols[idx]:
                if st.button(label, key=f"ep_btn_{idx}", width="stretch"):
                    queued_prompt = prompt

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        chat_box = st.container(height=420, border=True)
        with chat_box:
            if not st.session_state["ai_messages"]:
                render_html(
                    """
                    <div class="ns-empty-state">
                        <div class="ns-empty-title">Asisten AI Cerdas · Cloudflare Workers AI &amp; Failover</div>
                        <div class="ns-empty-body">
                            Klik <strong>Auto-Briefing Situasi</strong> atau ketik pertanyaan apa pun di bawah.
                            AI otomatis memilih kerangka analisis sesuai topik (Telemetri 10 Menit, Diagnostik Sensor Terputus, atau Prosedur P3K) berdasarkan data sensor dan kamera nyata Anda.
                        </div>
                    </div>
                    """
                )
            else:
                for msg in st.session_state["ai_messages"]:
                    role = msg["role"]
                    with st.chat_message("user" if role == "user" else "assistant"):
                        meta_txt = msg.get("meta", "")
                        if meta_txt:
                            st.caption(meta_txt)
                        st.markdown(msg["content"])

        user_input = st.chat_input("Tanya analisis kondisi sensor, sensor yang terputus, evakuasi, atau P3K...")
        prompt_to_send = queued_prompt or user_input

        preview_prompt = build_system_prompt(
            context_payload,
            user_question=prompt_to_send or "",
            response_style=resp_style,
        )

        if prompt_to_send:
            now_lbl = datetime.now().strftime("%H:%M:%S")
            st.session_state["ai_messages"].append(
                {"role": "user", "content": prompt_to_send, "meta": f"Anda · {now_lbl}"}
            )
            history_for_api = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["ai_messages"][-10:]
            ]
            t_start = time.monotonic()
            with chat_box:
                with st.chat_message("user"):
                    st.caption(f"Anda · {now_lbl}")
                    st.markdown(prompt_to_send)

                with st.chat_message("assistant"):
                    bot_meta = f"{spec.name} · {active_model} · {resp_style} · {now_lbl}"
                    st.caption(bot_meta)
                    reply = st.write_stream(
                        stream_with_smart_failover(
                            primary_provider_id=selected_pid,
                            primary_model=active_model,
                            primary_api_key=session_key,
                            primary_base_url=base_url,
                            fallback_provider_id=None if fb_choice == "none" else fb_choice,
                            fallback_model=None,
                            fallback_api_key=fb_key or st.session_state["ai_api_keys"].get(fb_choice, ""),
                            messages=history_for_api,
                            system_prompt=preview_prompt,
                            context_payload=context_payload,
                            temperature=float(temperature),
                            response_style=resp_style,
                        )
                    )
            elapsed_s = time.monotonic() - t_start
            st.session_state["ai_messages"].append(
                {
                    "role": "assistant",
                    "content": str(reply).strip(),
                    "meta": f"{spec.name} · {active_model} · {elapsed_s:.1f}d · {datetime.now().strftime('%H:%M:%S')}",
                }
            )

        emg_bar_html = "".join(
            f'<a href="tel:{c.number}" class="ns-emg-btn" '
            f'style="padding:10px 14px;flex-direction:row;align-items:center;gap:8px;">'
            f'{ICONS["phone"]}<span style="font-weight:700;color:#F8FAFC;">{c.title}</span>'
            f'<span class="ns-emg-num">{c.number}</span></a>'
            for c in EMERGENCY_CONTACTS[:4]
        )
        render_html(
            f'<div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:12px;margin-bottom:10px;">{emg_bar_html}</div>'
        )

        with st.expander("Laporan Darurat Siap Kirim & Inspeksi Konteks AI", expanded=False):
            st.caption("Teks laporan siap salin untuk Damkar/Polisi/BPBD:")
            st.code(build_emergency_report_text(latest_dict, node_id=snap["esp32_client_id"]), language=None)
            st.caption(f"System Prompt & Konteks Telemetri Aktual ({len(recent_rows)} sampel terakhir):")
            st.code(preview_prompt, language="text")