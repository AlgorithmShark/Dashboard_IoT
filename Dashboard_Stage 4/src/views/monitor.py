"""Tampilan Pemantauan Real-Time Stage 4 — Command Center Dark Mode."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from src.config import (
    ALERT_CLASSES,
    DEFAULT_NODE_LAT,
    DEFAULT_NODE_LOCATION_NAME,
    DEFAULT_NODE_LON,
    EMERGENCY_CONTACTS,
    KARHUTLA_FIELD_CHECKLIST,
    PREDICTION_TIMEOUT_SEC,
    SIMULATION_PRESETS,
    WAITING_STATUS,
    build_emergency_report_text,
)
from src.database import fetch_recent_telemetry
from src.iot_client import IoTBridge
from src.styles import (
    ICONS,
    plotly_base_layout,
    render_hardware_mirror_html,
    render_html,
    render_page_header,
    semantic_badge,
    status_pill,
)
from src.vision_engine import (
    LOCAL_KERAS_PATH,
    LOCAL_TFLITE_PATH,
    VisionResult,
    analyze_camera_frame,
    fetch_esp32_cam_snapshot,
)


def _format_delta(current: float, previous: float | None, unit: str, digits: int = 1) -> str:
    if previous is None:
        return "Pembacaan pertama"
    diff = current - previous
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{digits}f}{unit} dari sebelumnya"


def _hex_to_rgb(hex_color: str) -> list[int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return [148, 163, 184]
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def _build_sparkline_svg(values: list[float], stroke_color: str, grad_id: str) -> str:
    """Membuat grafik mini-sparkline SVG inline halus untuk kartu KPI."""
    clean = [float(v) for v in values if pd.notna(v)]
    if len(clean) < 2:
        pts_line = "0,26 200,26"
        pts_area = "0,26 200,26 200,36 0,36"
    else:
        tail = clean[-24:]
        v_min = min(tail)
        v_max = max(tail)
        span = (v_max - v_min) if (v_max - v_min) > 1e-6 else 1.0
        n = len(tail)
        coords = []
        for idx, val in enumerate(tail):
            x = round((idx / (n - 1)) * 200.0, 1)
            y = round(30.0 - ((val - v_min) / span) * 24.0, 1)
            coords.append((x, y))
        pts_line = " ".join(f"{x},{y}" for x, y in coords)
        pts_area = f"0,36 {pts_line} 200,36"

    return (
        f'<div class="ns-kpi-spark">'
        f'<svg viewBox="0 0 200 36" preserveAspectRatio="none">'
        f'<defs><linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{stroke_color}" stop-opacity="0.34"/>'
        f'<stop offset="100%" stop-color="{stroke_color}" stop-opacity="0.02"/>'
        f'</linearGradient></defs>'
        f'<polygon points="{pts_area}" fill="url(#{grad_id})"/>'
        f'<polyline points="{pts_line}" fill="none" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg></div>'
    )


def _build_main_timeseries_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    ts_labels = pd.to_datetime(df["timestamp"], errors="coerce")
    x_axis = ts_labels.dt.strftime("%H:%M:%S").fillna(df["timestamp"])

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["gas_adc"],
            name="Gas/Asap MQ-2 (ADC)",
            mode="lines+markers",
            marker={"size": 4, "color": "#38BDF8"},
            line={"color": "#38BDF8", "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["temperature_c"],
            name="Suhu DHT11 (°C)",
            mode="lines",
            line={"color": "#F59E0B", "width": 2.2},
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["humidity_pct"],
            name="Kelembapan DHT11 (%)",
            mode="lines",
            line={"color": "#10B981", "width": 2.1, "dash": "dot"},
            yaxis="y2",
        )
    )

    fig.add_hline(y=2000, line_dash="dash", line_color="#F59E0B", line_width=1.2)
    fig.add_hline(y=2800, line_dash="dash", line_color="#EF4444", line_width=1.4)

    layout = plotly_base_layout(height=300)
    layout.update(
        {
            "xaxis": {
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11.5, "color": "#94A3B8"},
                "linecolor": "#334155",
                "nticks": 8,
            },
            "yaxis": {
                "title": {"text": "MQ-2 (ADC)", "font": {"size": 12, "color": "#38BDF8"}},
                "range": [0, 4150],
                "tickvals": [0, 1000, 2000, 3000, 4000],
                "gridcolor": "#334155",
                "zeroline": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11.5, "color": "#CBD5E1"},
            },
            "yaxis2": {
                "title": {"text": "Suhu (°C) / Kelembapan (%)", "font": {"size": 12, "color": "#CBD5E1"}},
                "overlaying": "y",
                "side": "right",
                "range": [0, 100],
                "tickvals": [0, 25, 50, 75, 100],
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11.5, "color": "#CBD5E1"},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def _build_status_timeline_chart(df: pd.DataFrame) -> go.Figure:
    work = df.dropna(subset=["predicted_class"]).copy()
    fig = go.Figure()
    if work.empty:
        layout = plotly_base_layout(height=205)
        fig.update_layout(**layout)
        return fig

    ts_labels = pd.to_datetime(work["timestamp"], errors="coerce")
    x_axis = ts_labels.dt.strftime("%H:%M:%S").fillna(work["timestamp"])
    classes = work["predicted_class"].astype(int).tolist()
    colors = [ALERT_CLASSES[c].color if c in ALERT_CLASSES else "#64748B" for c in classes]
    labels = [ALERT_CLASSES[c].name if c in ALERT_CLASSES else "-" for c in classes]

    fig.add_trace(
        go.Bar(
            x=x_axis,
            y=[c + 1 for c in classes],
            marker={"color": colors, "line": {"width": 0}},
            customdata=labels,
            hovertemplate="Waktu: %{x}<br>Status: %{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    layout = plotly_base_layout(height=205)
    layout.update(
        {
            "margin": {"l": 76, "r": 20, "t": 12, "b": 34},
            "xaxis": {
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": "#94A3B8"},
                "nticks": 8,
            },
            "yaxis": {
                "range": [0, 4.4],
                "tickvals": [1, 2, 3, 4],
                "ticktext": ["Aman", "Waspada", "Siaga", "Bahaya"],
                "gridcolor": "#334155",
                "tickfont": {"size": 12, "color": "#CBD5E1"},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def _build_node_map_deck(
    *,
    node_id: str,
    lat: float,
    lon: float,
    location_name: str,
    coord_source: str,
    status_name: str,
    status_color: str,
    temp_val: float | None,
    hum_val: float | None,
    gas_val: float | None,
) -> pdk.Deck:
    rgb = _hex_to_rgb(status_color)
    t_str = f"{temp_val:.1f} °C" if temp_val is not None else "Putus"
    h_str = f"{hum_val:.1f} %" if hum_val is not None else "Putus"
    g_str = f"{int(round(gas_val))} ADC" if gas_val is not None else "Putus"

    map_df = pd.DataFrame(
        [
            {
                "lat": float(lat),
                "lon": float(lon),
                "node_id": node_id,
                "location": location_name,
                "coord_source": coord_source,
                "status": status_name,
                "temp": t_str,
                "hum": h_str,
                "gas": g_str,
                "fill_color": rgb + [240],
                "inner_glow_color": rgb + [85],
                "outer_glow_color": rgb + [35],
            }
        ]
    )

    outer_glow = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="outer_glow_color",
        get_line_color="inner_glow_color",
        stroked=True,
        line_width_min_pixels=1,
        get_radius=950,
        pickable=False,
    )
    inner_glow = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="inner_glow_color",
        get_line_color="fill_color",
        stroked=True,
        line_width_min_pixels=1.5,
        get_radius=460,
        pickable=False,
    )
    pin_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="fill_color",
        get_line_color=[248, 250, 252, 235],
        stroked=True,
        line_width_min_pixels=2,
        get_radius=170,
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=float(lat),
        longitude=float(lon),
        zoom=12.5,
        pitch=35,
    )

    return pdk.Deck(
        layers=[outer_glow, inner_glow, pin_layer],
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": (
                "<b>{node_id}</b> ({coord_source})<br/>"
                "{location}<br/>"
                "Status: <b>{status}</b><br/>"
                "Suhu: {temp} · Lembap: {hum}<br/>"
                "Gas MQ-2: {gas}"
            ),
            "style": {
                "backgroundColor": "#1E293B",
                "color": "#F8FAFC",
                "border": "1px solid #334155",
                "borderRadius": "8px",
                "fontSize": "12px",
            },
        },
    )


def _render_global_status_banner(
    class_id: int | None,
    is_waiting: bool,
    latest_dict: dict | None,
    age_sec: float | None,
    model_loaded: bool,
) -> None:
    if not model_loaded and class_id is None:
        color = "#38BDF8"
        bg = "rgba(56, 189, 248, 0.12)"
        border = "rgba(56, 189, 248, 0.40)"
        code = "NO MODEL"
        title = "Model ML Belum Dimuat"
        sub = "Unggah atau aktifkan file .joblib di halaman Model ML untuk memulai klasifikasi 4 kelas."
        show_emergency = False
    elif is_waiting or class_id is None or class_id not in ALERT_CLASSES:
        color = WAITING_STATUS["color"]
        bg = WAITING_STATUS["bg_tint"]
        border = WAITING_STATUS["border_tint"]
        code = WAITING_STATUS["short_code"]
        title = "Menunggu Telemetri Aktif"
        sub = (
            f"Tidak ada data baru selama {age_sec:.0f} detik (batas {int(PREDICTION_TIMEOUT_SEC)}d). "
            "Kirim data simulasi atau hubungkan perangkat ESP32."
            if age_sec is not None
            else "Sistem siap menerima data dari MQTT Live, USB Serial, atau Mode Simulasi."
        )
        show_emergency = False
    else:
        spec = ALERT_CLASSES[class_id]
        color = spec.color
        bg = spec.bg_tint
        border = spec.border_tint
        code = spec.short_code
        temp_s = (
            f"{latest_dict['temperature_c']:.1f}°C"
            if (latest_dict and latest_dict.get("temperature_c") is not None)
            else "Putus"
        )
        gas_s = (
            f"{int(round(latest_dict['gas_adc']))} ADC"
            if (latest_dict and latest_dict.get("gas_adc") is not None)
            else "Putus"
        )
        title = f"STATUS GLOBAL: {spec.name.upper()} (Kelas {spec.class_id}) · Suhu {temp_s} · Gas {gas_s}"
        sub = spec.recommended_action
        show_emergency = class_id >= 1

    badge_html = semantic_badge(code, color, bg, border)
    actions_html = ""
    if show_emergency:
        actions_html = (
            '<div class="ns-global-banner-actions">'
            f'<a href="tel:113" class="ns-emg-btn" style="padding:7px 13px;flex-direction:row;align-items:center;gap:6px;">{ICONS["phone"]} <span>Damkar 113</span></a>'
            f'<a href="tel:110" class="ns-emg-btn" style="padding:7px 13px;flex-direction:row;align-items:center;gap:6px;">{ICONS["phone"]} <span>Polisi 110</span></a>'
            f'<a href="tel:119" class="ns-emg-btn" style="padding:7px 13px;flex-direction:row;align-items:center;gap:6px;">{ICONS["phone"]} <span>RS 119</span></a>'
            "</div>"
        )

    render_html(
        f"""
        <div class="ns-global-banner" style="background:{bg};border-color:{border};box-shadow:0 0 24px {bg};">
            <div class="ns-global-banner-left">
                {badge_html}
                <div>
                    <div class="ns-global-banner-title">{title}</div>
                    <div class="ns-global-banner-sub">{sub}</div>
                </div>
            </div>
            {actions_html}
        </div>
        """
    )


def render_monitor_view(bridge: IoTBridge, active_mode: str, is_technician: bool = True) -> None:
    snap = bridge.get_snapshot()
    model_meta = snap["model_meta"]
    latest = snap["latest"]
    is_waiting = snap["is_waiting"]
    age_sec = snap["age_sec"]

    if snap["mqtt_connected"]:
        conn_pill = status_pill(f"MQTT {snap['mqtt_host'] if is_technician else 'Terhubung'}", "#10B981", mono=is_technician)
    elif snap["serial_connected"]:
        conn_pill = status_pill(f"Serial {snap['serial_port'] if is_technician else 'Terhubung'}", "#10B981", mono=is_technician)
    elif active_mode == "Simulasi":
        conn_pill = status_pill("Mode Simulasi", "#38BDF8")
    else:
        conn_pill = status_pill("Standby", "#94A3B8")

    role_pill = status_pill("Teknisi" if is_technician else "Operator", "#10B981" if is_technician else "#38BDF8")
    pills_html = f"{role_pill}{conn_pill}"
    if is_technician:
        model_pill = (
            status_pill(f"{model_meta.get('filename', 'navya_model.joblib')}", "#10B981", mono=True)
            if snap["model_loaded"]
            else status_pill("Model belum dimuat", "#F59E0B")
        )
        rx_pill = status_pill(f"RX {snap['rx_count']} · TX {snap['tx_count']}", "#38BDF8", mono=True)
        pills_html += f"{model_pill}{rx_pill}"

    render_page_header(
        title="Command Center Pemantauan",
        subtitle="Pemantauan Karhutla real-time, peta geospasial node ESP32, visi kamera, dan tanggap darurat",
        pills_html=pills_html,
    )

    df_hist = fetch_recent_telemetry(limit=120)

    temp_val = latest.temperature_c if latest else (float(df_hist["temperature_c"].iloc[-1]) if not df_hist.empty else None)
    hum_val = latest.humidity_pct if latest else (float(df_hist["humidity_pct"].iloc[-1]) if not df_hist.empty else None)
    gas_val = latest.gas_adc if latest else (float(df_hist["gas_adc"].iloc[-1]) if not df_hist.empty else None)

    latest_dict = None
    if latest is not None:
        latest_dict = {
            "timestamp": latest.timestamp,
            "source": latest.source,
            "temperature_c": latest.temperature_c,
            "humidity_pct": latest.humidity_pct,
            "gas_adc": latest.gas_adc,
            "predicted_class": latest.prediction.class_id if latest.prediction else None,
            "predicted_label": latest.prediction.label if latest.prediction else None,
            "confidence": latest.prediction.confidence if latest.prediction else None,
        }
    elif not df_hist.empty:
        last_row = df_hist.iloc[-1]
        latest_dict = {
            "timestamp": str(last_row["timestamp"]),
            "source": str(last_row["source"]),
            "temperature_c": float(last_row["temperature_c"]),
            "humidity_pct": float(last_row["humidity_pct"]),
            "gas_adc": float(last_row["gas_adc"]),
            "predicted_class": int(last_row["predicted_class"]) if pd.notna(last_row["predicted_class"]) else None,
            "predicted_label": str(last_row["predicted_label"]) if pd.notna(last_row["predicted_label"]) else None,
            "confidence": float(last_row["confidence"]) if pd.notna(last_row["confidence"]) else None,
        }

    pred_obj = latest.prediction if latest else None
    cls_id = pred_obj.class_id if pred_obj else (latest_dict.get("predicted_class") if latest_dict else None)

    # 1. Global Status Banner Dinamis
    _render_global_status_banner(cls_id, is_waiting, latest_dict, age_sec, snap["model_loaded"])

    # 2. Panel Simulasi Ringkas (ketika Mode Simulasi aktif)
    if active_mode == "Simulasi":
        with st.container(border=True):
            render_html(
                '<div class="ns-panel-head" style="margin-bottom:10px;">'
                '<span class="ns-panel-title">Simulator Telemetri &amp; Skenario Karhutla</span>'
                '<span class="ns-panel-meta">Mode Simulasi Aktif</span>'
                "</div>"
            )
            sim_c1, sim_c2, sim_c3 = st.columns([2.1, 1.0, 1.0])
            with sim_c1:
                preset = st.selectbox(
                    "Skenario Simulasi",
                    options=list(SIMULATION_PRESETS.keys()) + ["Input manual"],
                    key="sim_preset_select",
                    label_visibility="collapsed",
                )
            with sim_c2:
                send_one = st.button("Kirim 1x Data", type="primary", width="stretch")
            with sim_c3:
                send_burst = st.button("Kirim 10x Data", width="stretch")

            sim_dht_ok = True
            sim_mq2_ok = True
            forward_hw = False
            if is_technician:
                sf1, sf2, sf3 = st.columns(3)
                with sf1:
                    sim_dht_ok = st.checkbox("DHT11 Aktif", value=True)
                with sf2:
                    sim_mq2_ok = st.checkbox("MQ-2 Aktif", value=True)
                with sf3:
                    forward_hw = st.checkbox("Teruskan PRED ke MQTT", value=False)

            manual_temp, manual_hum, manual_gas = 32.0, 54.0, 950
            if preset == "Input manual":
                m1, m2, m3 = st.columns(3)
                with m1:
                    manual_temp = st.slider("Suhu DHT11 (°C)", 18.0, 60.0, 32.0, 0.5)
                with m2:
                    manual_hum = st.slider("Kelembapan DHT11 (%)", 10.0, 95.0, 54.0, 1.0)
                with m3:
                    manual_gas = st.slider("Gas/Asap MQ-2 (ADC)", 50, 4095, 950, 10)

            if send_one:
                if preset == "Input manual":
                    bridge.emit_simulated_reading(
                        temperature_c=manual_temp,
                        humidity_pct=manual_hum,
                        gas_adc=manual_gas,
                        dht_ok=sim_dht_ok,
                        mq2_ok=sim_mq2_ok,
                        forward_to_hardware=forward_hw,
                    )
                else:
                    bridge.emit_simulated_reading(
                        preset_name=preset,
                        dht_ok=sim_dht_ok,
                        mq2_ok=sim_mq2_ok,
                        forward_to_hardware=forward_hw,
                    )
                st.rerun()

            if send_burst:
                if preset == "Input manual":
                    for i in range(10):
                        bridge.emit_simulated_reading(
                            temperature_c=min(60.0, manual_temp + (i - 4) * 0.4),
                            humidity_pct=max(10.0, manual_hum - (i - 4) * 0.8),
                            gas_adc=min(4095.0, max(50.0, manual_gas + (i - 4) * 35)),
                            dht_ok=sim_dht_ok,
                            mq2_ok=sim_mq2_ok,
                            forward_to_hardware=False,
                        )
                else:
                    for _ in range(10):
                        bridge.emit_simulated_reading(
                            preset_name=preset,
                            dht_ok=sim_dht_ok,
                            mq2_ok=sim_mq2_ok,
                            forward_to_hardware=False,
                        )
                st.rerun()

    # 3. Kartu KPI Modern dengan Mini-Sparkline Inline
    prev_temp = float(df_hist["temperature_c"].iloc[-2]) if len(df_hist) >= 2 else None
    prev_hum = float(df_hist["humidity_pct"].iloc[-2]) if len(df_hist) >= 2 else None
    prev_gas = float(df_hist["gas_adc"].iloc[-2]) if len(df_hist) >= 2 else None

    t_display = f"{temp_val:.1f}" if temp_val is not None else "--.-"
    h_display = f"{hum_val:.1f}" if hum_val is not None else "--.-"
    g_display = f"{int(round(gas_val))}" if gas_val is not None else "----"

    t_delta = (
        "Sensor DHT11 terputus"
        if (latest is not None and not latest.dht_ok)
        else (_format_delta(temp_val, prev_temp, " °C", 1) if temp_val is not None else "Menunggu data")
    )
    h_delta = (
        "Sensor DHT11 terputus"
        if (latest is not None and not latest.dht_ok)
        else (_format_delta(hum_val, prev_hum, "%", 1) if hum_val is not None else "Menunggu data")
    )
    g_delta = (
        "Sensor MQ-2 terputus"
        if (latest is not None and not latest.mq2_ok)
        else (_format_delta(gas_val, prev_gas, " ADC", 0) if gas_val is not None else "Skala ADC 0–4095")
    )

    t_tag, t_col = ("Putus", "#EF4444") if (latest is not None and not latest.dht_ok) else ("Normal", "#10B981")
    if temp_val is not None and (latest is None or latest.dht_ok):
        if temp_val >= 42:
            t_tag, t_col = "Kritis (>=42°C)", "#EF4444"
        elif temp_val >= 34:
            t_tag, t_col = "Hangat (>=34°C)", "#F59E0B"
        else:
            t_tag, t_col = "Normal (<34°C)", "#10B981"

    h_tag, h_col = ("Putus", "#EF4444") if (latest is not None and not latest.dht_ok) else ("Stabil", "#10B981")
    if hum_val is not None and (latest is None or latest.dht_ok):
        if hum_val < 35:
            h_tag, h_col = "Kering (<35%)", "#F97316"
        elif hum_val < 50:
            h_tag, h_col = "Sedang (<50%)", "#F59E0B"
        else:
            h_tag, h_col = "Lembap (>=50%)", "#10B981"

    g_tag, g_col = ("Putus", "#EF4444") if (latest is not None and not latest.mq2_ok) else ("Aman", "#10B981")
    if gas_val is not None and (latest is None or latest.mq2_ok):
        if gas_val >= 2800:
            g_tag, g_col = "Bahaya (>=2800)", "#EF4444"
        elif gas_val >= 2000:
            g_tag, g_col = "Siaga (>=2000)", "#F97316"
        elif gas_val >= 800:
            g_tag, g_col = "Waspada (>=800)", "#F59E0B"
        else:
            g_tag, g_col = "Aman (<800)", "#10B981"

    pin_t = '<span class="ns-stat-pin">GPIO33</span>' if is_technician else '<span class="ns-stat-pin">DHT11</span>'
    pin_h = '<span class="ns-stat-pin">GPIO33</span>' if is_technician else '<span class="ns-stat-pin">DHT11</span>'
    pin_g = '<span class="ns-stat-pin">GPIO34</span>' if is_technician else '<span class="ns-stat-pin">MQ-2</span>'

    spark_t = _build_sparkline_svg(df_hist["temperature_c"].tolist() if not df_hist.empty else [], t_col, "sparkT")
    spark_h = _build_sparkline_svg(df_hist["humidity_pct"].tolist() if not df_hist.empty else [], h_col, "sparkH")
    spark_g = _build_sparkline_svg(df_hist["gas_adc"].tolist() if not df_hist.empty else [], g_col, "sparkG")

    render_html(
        f"""
        <div class="ns-stat-grid">
            <div class="ns-stat-card" style="border-top-color:{t_col};box-shadow:0 8px 24px rgba(2,6,23,0.35), 0 0 18px {t_col}1A;">
                <div class="ns-stat-label">
                    <span>Suhu Udara</span>
                    {pin_t}
                </div>
                <div class="ns-stat-value-row">
                    <div class="ns-stat-num">
                        <span class="ns-stat-value">{t_display}</span>
                        <span class="ns-stat-unit">°C</span>
                    </div>
                    <span class="ns-stat-tag" style="color:{t_col};background:rgba(15,23,42,0.75);border-color:{t_col};">{t_tag}</span>
                </div>
                <div class="ns-stat-delta">{t_delta}</div>
                {spark_t}
            </div>
            <div class="ns-stat-card" style="border-top-color:{h_col};box-shadow:0 8px 24px rgba(2,6,23,0.35), 0 0 18px {h_col}1A;">
                <div class="ns-stat-label">
                    <span>Kelembapan Udara</span>
                    {pin_h}
                </div>
                <div class="ns-stat-value-row">
                    <div class="ns-stat-num">
                        <span class="ns-stat-value">{h_display}</span>
                        <span class="ns-stat-unit">%</span>
                    </div>
                    <span class="ns-stat-tag" style="color:{h_col};background:rgba(15,23,42,0.75);border-color:{h_col};">{h_tag}</span>
                </div>
                <div class="ns-stat-delta">{h_delta}</div>
                {spark_h}
            </div>
            <div class="ns-stat-card" style="border-top-color:{g_col};box-shadow:0 8px 24px rgba(2,6,23,0.35), 0 0 18px {g_col}1A;">
                <div class="ns-stat-label">
                    <span>Asap &amp; Gas (MQ-2)</span>
                    {pin_g}
                </div>
                <div class="ns-stat-value-row">
                    <div class="ns-stat-num">
                        <span class="ns-stat-value">{g_display}</span>
                        <span class="ns-stat-unit">ADC</span>
                    </div>
                    <span class="ns-stat-tag" style="color:{g_col};background:rgba(15,23,42,0.75);border-color:{g_col};">{g_tag}</span>
                </div>
                <div class="ns-stat-delta">{g_delta}</div>
                {spark_g}
            </div>
        </div>
        """
    )

    # Hitung state prediksi untuk peta & panel kanan permanen
    if not snap["model_loaded"] and pred_obj is None:
        map_status_name = "Model Belum Dimuat"
        map_status_color = "#38BDF8"
    elif pred_obj is None or is_waiting:
        map_status_name = WAITING_STATUS["name"]
        map_status_color = WAITING_STATUS["color"]
    else:
        map_status_name = ALERT_CLASSES[pred_obj.class_id].name
        map_status_color = ALERT_CLASSES[pred_obj.class_id].color

    # 4. Layout Utama 2 Kolom Sejajar ([1.8, 1])
    col_main, col_side = st.columns([1.8, 1.0], gap="large")

    # ---------------- KOLOM KIRI: TABS ----------------
    with col_main:
        tab_map_trend, tab_vision_oled, tab_emergency = st.tabs(
            ["Peta & Grafik Tren", "Visi Kamera & Cermin OLED", "Pusat Tanggap Darurat & P3K"]
        )

        # TAB 1: Peta + Grafik Tren (vertikal penuh) + Timeline Status AI (vertikal penuh) + Log
        with tab_map_trend:
            with st.container(border=True):
                has_sensor_gps = bool(latest is not None and latest.lat is not None and latest.lon is not None)
                if has_sensor_gps:
                    map_lat = float(latest.lat)
                    map_lon = float(latest.lon)
                    coord_source = "GPS Sensor"
                    loc_label = "Koordinat GPS Live"
                else:
                    map_lat = float(st.session_state.get("node_lat", DEFAULT_NODE_LAT))
                    map_lon = float(st.session_state.get("node_lon", DEFAULT_NODE_LON))
                    coord_source = "Fallback"
                    loc_label = DEFAULT_NODE_LOCATION_NAME

                render_html(
                    f"""
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Peta Geospasial Node ESP32 · {loc_label}</span>
                        <span class="ns-panel-meta">{coord_source} · {map_lat:.6f}, {map_lon:.6f}</span>
                    </div>
                    """
                )
                deck = _build_node_map_deck(
                    node_id=snap["esp32_client_id"],
                    lat=map_lat,
                    lon=map_lon,
                    location_name=loc_label,
                    coord_source=coord_source,
                    status_name=map_status_name,
                    status_color=map_status_color,
                    temp_val=temp_val,
                    hum_val=hum_val,
                    gas_val=gas_val,
                )
                st.pydeck_chart(deck, width="stretch", height=270)

            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Grafik Tren Sensor Real-Time</span>
                        <span class="ns-panel-meta">120 titik terakhir</span>
                    </div>
                    """
                )
                if df_hist.empty:
                    render_html(
                        """
                        <div class="ns-empty-state">
                            <div class="ns-empty-title">Belum Ada Data Sensor Masuk</div>
                            <div class="ns-empty-body">
                                Pilih mode <strong>Simulasi</strong> di sidebar atau hubungkan ESP32, lalu klik <strong>Kirim 1x Data</strong>.
                            </div>
                        </div>
                        """
                    )
                else:
                    st.plotly_chart(_build_main_timeseries_chart(df_hist), width="stretch", config={"displayModeBar": False})

            if not df_hist.empty:
                with st.container(border=True):
                    render_html(
                        """
                        <div class="ns-panel-head">
                            <span class="ns-panel-title">Timeline Status AI (4 Kelas)</span>
                            <span class="ns-panel-meta">Aman · Waspada · Siaga · Bahaya</span>
                        </div>
                        """
                    )
                    if df_hist["predicted_class"].dropna().empty:
                        st.caption("Menunggu prediksi model AI untuk menampilkan timeline.")
                    else:
                        st.plotly_chart(_build_status_timeline_chart(df_hist), width="stretch", config={"displayModeBar": False})

                with st.container(border=True):
                    h_log1, h_log2 = st.columns([1.8, 1.0])
                    with h_log1:
                        render_html(
                            '<div class="ns-panel-head" style="margin-bottom:4px;"><span class="ns-panel-title">Log Telemetri Terbaru</span></div>'
                        )
                    with h_log2:
                        st.download_button(
                            "Unduh CSV",
                            data=df_hist.to_csv(index=False).encode("utf-8"),
                            file_name="live_log_navya_satya.csv",
                            mime="text/csv",
                            width="stretch",
                        )
                    cols_to_show = (
                        ["timestamp", "source", "temperature_c", "humidity_pct", "gas_adc", "predicted_label", "confidence", "pred_command"]
                        if is_technician
                        else ["timestamp", "temperature_c", "humidity_pct", "gas_adc", "predicted_label", "confidence"]
                    )
                    recent_view = df_hist.tail(8).iloc[::-1][cols_to_show].copy()
                    recent_view["timestamp"] = pd.to_datetime(recent_view["timestamp"], errors="coerce").dt.strftime("%H:%M:%S").fillna(recent_view["timestamp"])
                    recent_view["predicted_label"] = recent_view["predicted_label"].fillna("—").replace({"None": "—", "": "—"})
                    recent_view["confidence"] = recent_view["confidence"].apply(lambda x: f"{x * 100:.1f}%" if pd.notna(x) else "—")
                    if is_technician:
                        recent_view["pred_command"] = recent_view["pred_command"].fillna("—").replace({"None": "—", "": "—"})
                        recent_view.columns = ["Waktu", "Sumber", "Suhu", "Lembap", "Gas", "Status AI", "Conf", "PRED"]
                    else:
                        recent_view.columns = ["Waktu", "Suhu (°C)", "Lembap (%)", "Gas (ADC)", "Status AI", "Keyakinan"]
                    st.dataframe(recent_view, width="stretch", hide_index=True, height=210)

        # TAB 2: Visi Kamera & Cermin OLED
        with tab_vision_oled:
            with st.container(border=True):
                sh = snap.get("sensor_health", {})
                lat_txt = f"{snap['latency_ms']:.1f} ms" if snap.get("latency_ms") is not None else "—"
                render_html(
                    f"""
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Visi Kamera (ESP32-CAM) &amp; Kesehatan Sensor</span>
                        <span class="ns-panel-meta">Mode: {snap.get('inference_mode', '-')} · {lat_txt}</span>
                    </div>
                    <div style="display:flex;flex-wrap:wrap;gap:12px;margin-bottom:12px;font-size:0.86rem;font-weight:600;color:#CBD5E1;">
                        <span>DHT11: <strong style="color:#F8FAFC;">{sh.get('dht11', '-')}</strong></span> ·
                        <span>MQ-2: <strong style="color:#F8FAFC;">{sh.get('mq2', '-')}</strong></span> ·
                        <span>Kamera: <strong style="color:#F8FAFC;">{sh.get('camera_vision', '-')}</strong></span>
                    </div>
                    """
                )

                cam_source = st.radio(
                    "Sumber Gambar Kamera",
                    options=["ESP32-CAM (HTTP /capture)", "Upload Gambar Uji (Api/Asap)"],
                    horizontal=True,
                    key="cam_source_mode",
                )
                rf_model_id = st.text_input(
                    "Roboflow Model ID (opsional)",
                    value=st.session_state.get("rf_model_id", ""),
                    placeholder="Contoh: wildfire-detection-xxx/1",
                    key="rf_model_id",
                )
                rf_api_key = st.text_input(
                    "Roboflow API Key (opsional jika di .env)",
                    value=st.session_state.get("rf_api_key", ""),
                    type="password",
                    key="rf_api_key",
                )
                prefer_local = st.checkbox(
                    "Gunakan model lokal (fire_smoke_int8.tflite / .keras)",
                    value=(LOCAL_TFLITE_PATH.exists() or LOCAL_KERAS_PATH.exists()),
                )
                conf_th = st.slider("Ambang Confidence Vision", 0.15, 0.90, 0.45, 0.05)

                img_bytes_to_run = None
                if cam_source.startswith("ESP32-CAM"):
                    cam_url = st.text_input(
                        "URL Snapshot ESP32-CAM",
                        value=st.session_state.get("esp32_cam_url", "http://192.168.1.50/capture"),
                        key="esp32_cam_url",
                    )
                    live_cam = st.toggle(
                        "Live Kamera Otomatis (tiap 2 detik)",
                        value=False,
                        key="live_cam_auto",
                    )
                    manual_snap = st.button("Ambil & Analisis Frame ESP32-CAM", type="primary", width="stretch")

                    if manual_snap or live_cam:
                        ok_cam, raw_jpg, cam_msg = fetch_esp32_cam_snapshot(cam_url, timeout=1.5 if live_cam else 3.5)
                        if not ok_cam or raw_jpg is None:
                            err_res = VisionResult(
                                camera_ok=False,
                                status_label="Kamera Terputus",
                                has_fire=False,
                                has_smoke=False,
                                fire_conf=0.0,
                                smoke_conf=0.0,
                                top_conf=0.0,
                                error=cam_msg,
                            )
                            bridge.update_vision_result(err_res)
                            st.error(cam_msg)
                        else:
                            img_bytes_to_run = raw_jpg
                else:
                    up_img = st.file_uploader("Pilih foto api/asap/hutan (.jpg / .png)", type=["jpg", "jpeg", "png"])
                    if up_img is not None and st.button("Analisis Gambar Uji", type="primary", width="stretch"):
                        img_bytes_to_run = up_img.getvalue()

                if img_bytes_to_run is not None:
                    vres = analyze_camera_frame(
                        img_bytes_to_run,
                        prefer_local_onnx=prefer_local,
                        api_key=rf_api_key,
                        model_id=rf_model_id,
                        conf_threshold=float(conf_th),
                    )
                    bridge.update_vision_result(vres)
                    cur = snap["latest"]
                    bridge.process_reading(
                        temperature_c=cur.temperature_c if cur else None,
                        humidity_pct=cur.humidity_pct if cur else None,
                        gas_adc=cur.gas_adc if cur else None,
                        explicit_dht_ok=cur.dht_ok if cur else False,
                        explicit_mq2_ok=cur.mq2_ok if cur else False,
                        source="simulation" if (cur is None or cur.source == "simulation") else cur.source,
                        send_actuator=bridge.auto_publish_pred,
                    )
                    if not st.session_state.get("live_cam_auto", False):
                        st.rerun()

            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Cermin Perangkat Keras · OLED 128×64</span>
                        <span class="ns-panel-meta">LED &amp; Buzzer</span>
                    </div>
                    """
                )
                hw_mirror_html = render_hardware_mirror_html(
                    temperature_c=temp_val,
                    humidity_pct=hum_val,
                    gas_adc=gas_val,
                    class_id=pred_obj.class_id if pred_obj else None,
                    confidence=pred_obj.confidence if pred_obj else None,
                    is_waiting=is_waiting,
                )
                render_html(hw_mirror_html)

            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Hasil Deteksi Vision</span>
                        <span class="ns-panel-meta">ESP32-CAM</span>
                    </div>
                    """
                )
                lv = snap.get("latest_vision")
                if lv is None:
                    render_html(
                        """
                        <div class="ns-empty-state">
                            <div class="ns-empty-title">Belum Ada Frame Kamera Dianalisis</div>
                            <div class="ns-empty-body">
                                Hubungkan <strong>ESP32-CAM</strong> atau pilih <strong>Upload Gambar Uji</strong> di atas untuk menguji deteksi api dan asap.
                            </div>
                        </div>
                        """
                    )
                else:
                    if lv.error:
                        st.warning(f"Status Kamera: {lv.status_label} — {lv.error}")
                    else:
                        st.success(
                            f"Deteksi ({lv.backend}): {lv.status_label} | "
                            f"Api: {lv.fire_conf * 100:.0f}% | Asap: {lv.smoke_conf * 100:.0f}% | "
                            f"Latensi: {lv.latency_ms} ms"
                        )
                    if lv.annotated_image_bytes:
                        st.image(lv.annotated_image_bytes, caption=f"Hasil Kamera ({lv.timestamp})", width="stretch")

        # TAB 3: Pusat Tanggap Darurat & P3K
        with tab_emergency:
            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Pusat Tanggap Darurat &amp; Kontak Penting Karhutla</span>
                        <span class="ns-panel-meta">Panggilan cepat · Laporan insiden</span>
                    </div>
                    """
                )
                cards_html = []
                for c in EMERGENCY_CONTACTS:
                    cards_html.append(
                        f"""
                        <a href="tel:{c.number}" class="ns-emg-btn">
                            <div class="ns-emg-top">
                                <span style="display:inline-flex;align-items:center;gap:6px;color:#F8FAFC;">{ICONS['phone']}{c.title}</span>
                                <span class="ns-emg-num">{c.number}</span>
                            </div>
                            <div class="ns-emg-role">{c.role}</div>
                        </a>
                        """
                    )
                render_html(f'<div class="ns-emg-grid">{"".join(cards_html)}</div>')

                report_text = build_emergency_report_text(latest_dict, node_id=snap["esp32_client_id"])
                st.caption("Teks Laporan Kejadian Siap Kirim (klik ikon Salin di pojok kanan kotak):")
                st.code(report_text, language=None)
                st.download_button(
                    "Unduh Laporan Darurat (.txt)",
                    data=report_text.encode("utf-8"),
                    file_name="laporan_darurat_karhutla.txt",
                    mime="text/plain",
                    width="stretch",
                )

                st.caption("Panduan Tindakan Cepat & P3K Lapangan:")
                checklist_html = "".join(
                    f"<div style='margin-bottom:10px;font-size:0.86rem;line-height:1.5;'>"
                    f"<strong style='color:#34D399;'>{item['judul']}</strong><br/>"
                    f"<span style='color:#CBD5E1;'>{item['isi']}</span></div>"
                    for item in KARHUTLA_FIELD_CHECKLIST
                )
                render_html(
                    f"<div style='background:#0F172A;border:1px solid #334155;border-radius:12px;padding:15px 17px;margin-top:4px;'>{checklist_html}</div>"
                )

            render_html(
                """
                <div class="ns-disclaimer">
                    <strong>Catatan Keselamatan:</strong> MQ-2 dicatu 3.3V dengan skala ADC 0–4095. Rekomendasi AI bersifat pendukung keputusan dan bukan pengganti alarm kebakaran resmi.
                </div>
                """
            )

    # ---------------- KOLOM KANAN PERMANEN: PREDIKSI MODEL AI & RINGKASAN KAMERA/AKTUATOR ----------------
    with col_side:
        with st.container(border=True):
            conf_val = pred_obj.confidence if pred_obj else None
            probs = pred_obj.probabilities if pred_obj else {ALERT_CLASSES[c].name: 0.0 for c in [0, 1, 2, 3]}

            if not snap["model_loaded"] and pred_obj is None:
                st_color, st_bg, st_border = "#38BDF8", "rgba(56, 189, 248, 0.12)", "rgba(56, 189, 248, 0.4)"
                st_title = "Model Belum Dimuat"
                st_conf_str = "—"
                st_desc = "Unggah file .joblib di menu Model ML untuk memprediksi."
                cmd_tag = "NO MODEL"
            elif pred_obj is None or is_waiting:
                st_color = WAITING_STATUS["color"]
                st_bg = WAITING_STATUS["bg_tint"]
                st_border = WAITING_STATUS["border_tint"]
                st_title = WAITING_STATUS["name"]
                st_conf_str = f">{int(PREDICTION_TIMEOUT_SEC)}d" if pred_obj is not None else "—"
                st_desc = (
                    f"Tidak ada data baru selama {age_sec:.0f} detik. LED dan buzzer dimatikan."
                    if age_sec is not None
                    else "Menunggu data pertama dari ESP32 atau simulator."
                )
                cmd_tag = "MENUNGGU"
            else:
                spec = ALERT_CLASSES[pred_obj.class_id]
                st_color, st_bg, st_border = spec.color, spec.bg_tint, spec.border_tint
                st_title = f"Kelas {pred_obj.class_id} · {spec.name}"
                st_conf_str = f"{conf_val * 100:.1f}%"
                st_desc = f"{spec.description} (Mode: {snap.get('inference_mode', '-')})"
                cmd_tag = spec.pred_command if is_technician else spec.short_code

            prob_rows_html = []
            for cid in [0, 1, 2, 3]:
                c_spec = ALERT_CLASSES[cid]
                p_val = float(probs.get(c_spec.name, 0.0))
                p_pct = max(0.0, min(100.0, p_val * 100.0))
                bar_color = c_spec.color if (not is_waiting and pred_obj and pred_obj.class_id == cid) else "#475569"
                prob_rows_html.append(
                    f"""
                    <div class="ns-prob-row">
                        <span class="ns-prob-label">{c_spec.name}</span>
                        <div class="ns-prob-track">
                            <div class="ns-prob-fill" style="width:{p_pct:.1f}%;background:{bar_color};"></div>
                        </div>
                        <span class="ns-prob-val">{p_pct:.1f}%</span>
                    </div>
                    """
                )

            age_meta = f"{age_sec:.1f}d" if age_sec is not None else "Standby"
            render_html(
                f"""
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Prediksi Model AI</span>
                    <span class="ns-panel-meta">{cmd_tag} · {age_meta}</span>
                </div>
                <div class="ns-status-box" style="background:{st_bg};border-color:{st_border};box-shadow:0 0 18px {st_bg};">
                    <div class="ns-status-top">
                        <span class="ns-status-name" style="color:{st_color};">
                            <span class="ns-dot" style="background:{st_color};width:10px;height:10px;"></span>
                            {st_title}
                        </span>
                        <span class="ns-status-conf" style="color:{st_color};">{st_conf_str}</span>
                    </div>
                    <div class="ns-status-desc">{st_desc}</div>
                </div>
                <div style="font-size:0.84rem;font-weight:700;color:#CBD5E1;margin-bottom:8px;">
                    Distribusi Probabilitas 4 Kelas
                </div>
                <div class="ns-prob-list">
                    {"".join(prob_rows_html)}
                </div>
                """
            )

        # Ringkasan Status Kamera & Aktuator (permanen di bawah Prediksi Model AI)
        with st.container(border=True):
            sh = snap.get("sensor_health", {})
            lv = snap.get("latest_vision")
            cam_summary = (
                f"{lv.status_label} (Api {lv.fire_conf * 100:.0f}%)"
                if (lv and not lv.error)
                else (lv.status_label if lv else sh.get("camera_vision", "Standby"))
            )
            if is_waiting or pred_obj is None or pred_obj.class_id not in ALERT_CLASSES:
                led_summary = WAITING_STATUS["led_state"]
                buz_summary = WAITING_STATUS["buzzer_state"]
            else:
                act_spec = ALERT_CLASSES[pred_obj.class_id]
                led_summary = act_spec.led_state
                buz_summary = act_spec.buzzer_state

            lat_txt = f"{snap['latency_ms']:.1f} ms" if snap.get("latency_ms") is not None else "—"
            tech_rows = (
                f"""
                <div class="ns-summary-row">
                    <span class="ns-summary-key">Mode Inferensi</span>
                    <span class="ns-summary-val">{snap.get('inference_mode', '-')} ({lat_txt})</span>
                </div>
                """
                if is_technician
                else ""
            )

            render_html(
                f"""
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Status Kamera &amp; Aktuator</span>
                    <span class="ns-panel-meta">Ringkasan Live</span>
                </div>
                <div class="ns-summary-grid">
                    <div class="ns-summary-row">
                        <span class="ns-summary-key">Kamera Vision</span>
                        <span class="ns-summary-val">{cam_summary}</span>
                    </div>
                    <div class="ns-summary-row">
                        <span class="ns-summary-key">Sensor DHT11 / MQ-2</span>
                        <span class="ns-summary-val">{sh.get('dht11', '-')} · {sh.get('mq2', '-')}</span>
                    </div>
                    <div class="ns-summary-row">
                        <span class="ns-summary-key">Indikator LED</span>
                        <span class="ns-summary-val">{led_summary}</span>
                    </div>
                    <div class="ns-summary-row">
                        <span class="ns-summary-key">Alarm Buzzer</span>
                        <span class="ns-summary-val">{buz_summary}</span>
                    </div>
                    {tech_rows}
                </div>
                """
            )
