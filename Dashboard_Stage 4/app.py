"""Navya Satya — Dashboard Pemantauan & Deteksi Dini Kebakaran Hutan (Karhutla).

Samsung Innovation Campus Batch 8 · Stage 4 Command Center Dark Mode.
"""

from __future__ import annotations

import streamlit as st
from streamlit_js_eval import streamlit_js_eval

from src.config import (
    ALERT_CLASSES,
    DEFAULT_MQTT_HOST,
    DEFAULT_MQTT_PORT,
    DEFAULT_MQTT_TOPIC_DATA,
    DEFAULT_MQTT_TOPIC_PRED,
    DEFAULT_NODE_LAT,
    DEFAULT_NODE_LON,
    DEFAULT_SERIAL_BAUD,
)
from src.database import clear_telemetry
from src.iot_client import IoTBridge, SERIAL_AVAILABLE, list_serial_ports
from src.styles import BRAND_MARK_SVG, ICONS, inject_global_styles, render_html
from src.views.assistant import render_assistant_view
from src.views.model_ml import render_model_ml_view
from src.views.monitor import render_monitor_view
from src.views.testing_hardware import render_testing_hardware_view

st.set_page_config(
    page_title="Navya Satya · Command Center Karhutla",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource
def get_iot_bridge() -> IoTBridge:
    return IoTBridge()


def _render_sidebar(bridge: IoTBridge) -> tuple[str, str, bool, bool]:
    snap = bridge.get_snapshot()

    with st.sidebar:
        render_html(
            f"""
            <div class="ns-brand">
                {BRAND_MARK_SVG}
                <div>
                    <div class="ns-brand-title">Navya Satya</div>
                    <div class="ns-brand-sub">Command Center · Karhutla AI</div>
                </div>
            </div>
            """
        )

        # Role Switcher di bagian atas sidebar
        st.session_state.setdefault("ui_role", "Mode Operator")
        role_choice = st.segmented_control(
            "Peran Tampilan",
            options=["Mode Operator", "Mode Teknisi"],
            default=st.session_state["ui_role"],
            key="sidebar_role_switcher",
            width="stretch",
            label_visibility="collapsed",
        )
        if role_choice:
            st.session_state["ui_role"] = role_choice
        is_technician = st.session_state["ui_role"] == "Mode Teknisi"

        if "active_page" not in st.session_state:
            st.session_state["active_page"] = "Pemantauan"

        nav_pages = ["Pemantauan", "Model ML", "Asisten AI", "Uji & Perangkat"]
        with st.container(key="ns_nav"):
            for nav_item in nav_pages:
                is_active = st.session_state["active_page"] == nav_item
                if st.button(
                    nav_item,
                    key=f"nav_btn_{nav_item}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["active_page"] = nav_item
                    st.rerun()
        page = st.session_state["active_page"]

        latest = snap["latest"]
        if latest and latest.prediction and not snap["is_waiting"] and latest.prediction.class_id >= 1:
            spec = ALERT_CLASSES[latest.prediction.class_id]
            t_side = f"{latest.temperature_c:.1f}°C" if latest.temperature_c is not None else "Putus"
            g_side = f"{int(round(latest.gas_adc))} ADC" if latest.gas_adc is not None else "Putus"
            render_html(
                f"""
                <div style="background:{spec.bg_tint};border:1px solid {spec.border_tint};border-radius:12px;padding:11px 13px;margin-top:12px;">
                    <div style="font-size:0.83rem;font-weight:700;color:{spec.color};display:flex;align-items:center;gap:6px;">
                        <span class="ns-dot" style="background:{spec.color};"></span>
                        STATUS: {spec.short_code}
                    </div>
                    <div style="font-size:0.79rem;font-weight:600;color:#F8FAFC;margin-top:4px;">
                        Suhu {t_side} · Gas {g_side}
                    </div>
                    <a href="tel:113" style="display:inline-flex;align-items:center;gap:6px;margin-top:8px;font-size:0.8rem;font-weight:700;color:{spec.color};text-decoration:none;">
                        {ICONS['phone']} Hubungi Damkar (113)
                    </a>
                </div>
                """
            )

        # Panel Sumber Koneksi & Utilitas di bagian bawah sidebar (tampil di semua halaman)
        st.markdown(
            '<div style="font-size:0.78rem;font-weight:700;color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;margin:16px 0 6px 2px;">Sumber Koneksi &amp; Utilitas</div>',
            unsafe_allow_html=True,
        )
        source_mode = st.selectbox(
            "Mode koneksi",
            options=["MQTT Live", "USB Serial", "Simulasi"],
            index=0 if (snap["mqtt_connected"] or snap["mqtt_status"] == "Menghubungkan...") else (1 if snap["serial_connected"] else 2),
            label_visibility="collapsed",
            key="sidebar_source_mode",
        )

        if source_mode == "Simulasi":
            if st.button("Kirim 1x Data", type="primary", width="stretch", key="sidebar_quick_sim"):
                preset_name = st.session_state.get("sim_preset_select", "Hutan Normal (Aman)")
                if preset_name == "Input manual":
                    preset_name = "Hutan Normal (Aman)"
                bridge.emit_simulated_reading(preset_name=preset_name)
                st.rerun()

        if source_mode == "MQTT Live":
            if is_technician:
                with st.expander("Pengaturan MQTT", expanded=not snap["mqtt_connected"]):
                    host = st.text_input("Broker", value=snap["mqtt_host"] or DEFAULT_MQTT_HOST)
                    port_raw = st.text_input("Port", value=str(snap["mqtt_port"] or DEFAULT_MQTT_PORT))
                    try:
                        port = int(port_raw.strip())
                    except ValueError:
                        port = DEFAULT_MQTT_PORT
                    topic_data = st.text_input("Topic Data", value=snap["mqtt_topic_data"] or DEFAULT_MQTT_TOPIC_DATA)
                    topic_pred = st.text_input("Topic Prediksi", value=snap["mqtt_topic_pred"] or DEFAULT_MQTT_TOPIC_PRED)
                    if "mqtt_auto_pub" not in st.session_state:
                        st.session_state["mqtt_auto_pub"] = True
                    auto_pub = st.checkbox("Auto-kirim PRED ke ESP32", key="mqtt_auto_pub")
                    bridge.auto_publish_pred = bool(auto_pub)

                    if not snap["mqtt_connected"]:
                        if st.button("Hubungkan MQTT", type="primary", width="stretch"):
                            ok, msg = bridge.connect_mqtt(
                                host=host,
                                port=port,
                                topic_data=topic_data,
                                topic_pred=topic_pred,
                                auto_publish_pred=bool(auto_pub),
                            )
                            if not ok:
                                st.error(msg)
                            st.rerun()
                    else:
                        if st.button("Putuskan MQTT", width="stretch"):
                            bridge.disconnect_mqtt()
                            st.rerun()
            else:
                if not snap["mqtt_connected"]:
                    if st.button("Hubungkan MQTT", type="primary", width="stretch", key="op_connect_mqtt"):
                        ok, msg = bridge.connect_mqtt(
                            host=snap["mqtt_host"] or DEFAULT_MQTT_HOST,
                            port=int(snap["mqtt_port"] or DEFAULT_MQTT_PORT),
                            topic_data=snap["mqtt_topic_data"] or DEFAULT_MQTT_TOPIC_DATA,
                            topic_pred=snap["mqtt_topic_pred"] or DEFAULT_MQTT_TOPIC_PRED,
                            auto_publish_pred=True,
                        )
                        if not ok:
                            st.error(msg)
                        st.rerun()
                else:
                    if st.button("Putuskan MQTT", width="stretch", key="op_disconnect_mqtt"):
                        bridge.disconnect_mqtt()
                        st.rerun()

            if snap["mqtt_error"]:
                st.caption(f"Kendala MQTT: {snap['mqtt_error']}")

        elif source_mode == "USB Serial":
            if not SERIAL_AVAILABLE:
                st.caption("pyserial belum terpasang pada environment ini.")
            else:
                ports = list_serial_ports()
                port_choices = [p["device"] for p in ports]
                with st.expander("Pengaturan USB Serial", expanded=not snap["serial_connected"]):
                    if not port_choices:
                        st.caption("Tidak ada port COM terdeteksi. Hubungkan kabel USB ESP32 lalu muat ulang.")
                    else:
                        chosen_port = st.selectbox("Port COM", options=port_choices)
                        baud = st.number_input("Baud rate", value=DEFAULT_SERIAL_BAUD, step=9600) if is_technician else DEFAULT_SERIAL_BAUD
                        if not snap["serial_connected"]:
                            if st.button("Buka Serial", type="primary", width="stretch"):
                                ok, msg = bridge.connect_serial(chosen_port, int(baud))
                                if not ok:
                                    st.error(msg)
                                st.rerun()
                        else:
                            if st.button("Tutup Serial", width="stretch"):
                                bridge.disconnect_serial()
                                st.rerun()
                if snap["serial_error"]:
                    st.caption(f"Kendala Serial: {snap['serial_error']}")

        mqtt_dot = "#10B981" if snap["mqtt_connected"] else "#64748B"
        ser_dot = "#10B981" if snap["serial_connected"] else "#64748B"
        tx_rx_row = (
            f'<div class="ns-side-row"><span>TX / RX</span>'
            f'<span class="ns-side-val">{snap["last_pred_command"] or "—"} · TX {snap["tx_count"]} / RX {snap["rx_count"]}</span></div>'
            if is_technician
            else ""
        )
        render_html(
            f"""
            <div class="ns-side-box">
                <div class="ns-side-row">
                    <span>MQTT</span>
                    <span class="ns-side-val"><span class="ns-dot" style="background:{mqtt_dot};margin-right:6px;"></span>{snap['mqtt_status']}</span>
                </div>
                <div class="ns-side-row">
                    <span>Serial</span>
                    <span class="ns-side-val"><span class="ns-dot" style="background:{ser_dot};margin-right:6px;"></span>{snap['serial_status']}</span>
                </div>
                {tx_rx_row}
            </div>
            """
        )

        auto_refresh = st.toggle(
            "Auto-refresh 2 detik",
            value=True,
            help="Muat ulang pembacaan sensor tiap 2 detik.",
        )

        st.session_state.setdefault("node_lat", DEFAULT_NODE_LAT)
        st.session_state.setdefault("node_lon", DEFAULT_NODE_LON)
        st.session_state.setdefault("geo_request_active", False)
        st.session_state.setdefault("geo_req_nonce", 0)
        st.session_state.setdefault("geo_feedback", None)
        st.session_state.setdefault("pending_geo_coords", None)

        if is_technician:
            with st.expander("Koordinat GPS Node (Fallback)"):
                if st.session_state["pending_geo_coords"] is not None:
                    p_lat, p_lon = st.session_state["pending_geo_coords"]
                    st.session_state["pending_geo_coords"] = None
                    st.session_state["node_lat"] = float(p_lat)
                    st.session_state["node_lon"] = float(p_lon)
                    st.session_state["sidebar_node_lat"] = float(p_lat)
                    st.session_state["sidebar_node_lon"] = float(p_lon)

                lat_in = st.number_input(
                    "Latitude",
                    min_value=-90.0,
                    max_value=90.0,
                    value=float(st.session_state["node_lat"]),
                    format="%.6f",
                    step=0.0001,
                    key="sidebar_node_lat",
                )
                lon_in = st.number_input(
                    "Longitude",
                    min_value=-180.0,
                    max_value=180.0,
                    value=float(st.session_state["node_lon"]),
                    format="%.6f",
                    step=0.0001,
                    key="sidebar_node_lon",
                )
                if abs(lat_in - float(st.session_state["node_lat"])) > 1e-7 or abs(lon_in - float(st.session_state["node_lon"])) > 1e-7:
                    st.session_state["node_lat"] = float(lat_in)
                    st.session_state["node_lon"] = float(lon_in)

                if st.button("Gunakan Lokasi Saya Saat Ini", width="stretch", key="btn_use_my_location"):
                    st.session_state["geo_req_nonce"] += 1
                    st.session_state["geo_request_active"] = True
                    st.session_state["geo_feedback"] = None
                    st.rerun()

                if st.session_state["geo_request_active"]:
                    st.caption("Meminta izin lokasi dari browser...")
                    geo_res = streamlit_js_eval(
                        js_expressions="""
                        new Promise((resolve) => {
                            if (!navigator.geolocation) {
                                resolve({error: "Browser tidak mendukung Geolocation API."});
                                return;
                            }
                            navigator.geolocation.getCurrentPosition(
                                (pos) => resolve({lat: pos.coords.latitude, lon: pos.coords.longitude}),
                                (err) => resolve({error: err.message || "Izin lokasi ditolak oleh browser."}),
                                {enableHighAccuracy: true, timeout: 8000, maximumAge: 0}
                            );
                        })
                        """,
                        key=f"geo_eval_{st.session_state['geo_req_nonce']}",
                    )
                    if isinstance(geo_res, dict):
                        st.session_state["geo_request_active"] = False
                        if "lat" in geo_res and "lon" in geo_res:
                            new_lat = float(geo_res["lat"])
                            new_lon = float(geo_res["lon"])
                            st.session_state["pending_geo_coords"] = (new_lat, new_lon)
                            st.session_state["geo_feedback"] = (
                                "ok",
                                f"Lokasi browser diterapkan ({new_lat:.6f}, {new_lon:.6f}).",
                            )
                        else:
                            err_msg = str(geo_res.get("error") or "Izin lokasi ditolak oleh browser.")
                            st.session_state["geo_feedback"] = (
                                "warn",
                                f"Tidak dapat mengambil lokasi browser: {err_msg}",
                            )
                        st.rerun()

                if st.session_state["geo_feedback"] is not None:
                    fb_kind, fb_msg = st.session_state["geo_feedback"]
                    if fb_kind == "ok":
                        st.success(fb_msg)
                    else:
                        st.warning(fb_msg)

            with st.expander("Utilitas"):
                if st.button("Hapus riwayat SQLite", width="stretch"):
                    clear_telemetry()
                    st.rerun()

    return page, source_mode, auto_refresh, is_technician


def main() -> None:
    inject_global_styles()
    bridge = get_iot_bridge()
    page, source_mode, auto_refresh, is_technician = _render_sidebar(bridge)

    if page == "Pemantauan":
        if auto_refresh:
            @st.fragment(run_every="2s")
            def _live_monitor_fragment() -> None:
                render_monitor_view(bridge, source_mode, is_technician=is_technician)

            _live_monitor_fragment()
        else:
            render_monitor_view(bridge, source_mode, is_technician=is_technician)

    elif page == "Model ML":
        render_model_ml_view(bridge)

    elif page == "Asisten AI":
        render_assistant_view(bridge)

    elif page == "Uji & Perangkat":
        render_testing_hardware_view(bridge, is_technician=is_technician)


if __name__ == "__main__":
    main()
