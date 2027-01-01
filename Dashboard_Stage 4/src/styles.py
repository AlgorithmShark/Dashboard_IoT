"""Sistem desain visual Navya Satya — Command Center Dark Mode."""

from __future__ import annotations

from typing import Dict, Optional

import streamlit as st

from src.config import ALERT_CLASSES, WAITING_STATUS

ICONS: Dict[str, str] = {
    "activity": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "database": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>',
    "message": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "cpu": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "radio": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/><circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/></svg>',
    "shield": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "phone": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z"/></svg>',
    "alert": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
}

BRAND_MARK_SVG = (
    '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="cmdEmerald" x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#10B981"/><stop offset="100%" stop-color="#059669"/>'
    '</linearGradient></defs>'
    '<rect x="1" y="1" width="22" height="22" rx="7" fill="url(#cmdEmerald)"/>'
    '<path d="M7.5 16.5L12 7L16.5 16.5" stroke="#0B1120" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="12" cy="14" r="1.5" fill="#ECFDF5"/>'
    '</svg>'
)


def render_html(html: str) -> None:
    """Merender blok HTML di Streamlit dengan aman."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_global_styles() -> None:
    """Menyuntikkan CSS Command Center Dark Mode."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

        :root {
            --bg-canvas: #0B1120;
            --bg-sidebar: #0F172A;
            --bg-surface: #1E293B;
            --bg-surface-elevated: #263349;
            --border-subtle: #334155;
            --border-strong: #475569;
            --ink-primary: #F8FAFC;
            --ink-secondary: #CBD5E1;
            --ink-muted: #94A3B8;
            --accent-emerald: #10B981;
            --accent-emerald-glow: rgba(16, 185, 129, 0.22);
            --accent-amber: #F59E0B;
            --accent-orange: #F97316;
            --accent-red: #EF4444;
            --accent-cyan: #38BDF8;
            --radius-md: 10px;
            --radius-lg: 12px;
            --shadow-card: 0 8px 24px rgba(2, 6, 23, 0.35), 0 1px 2px rgba(0, 0, 0, 0.25);
            --shadow-glow-active: 0 0 22px rgba(16, 185, 129, 0.16);
            --ease-ui: cubic-bezier(0.22, 1, 0.36, 1);
            --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-sans);
            color: var(--ink-primary);
            background-color: var(--bg-canvas);
            font-size: 14.5px;
            -webkit-font-smoothing: antialiased;
        }

        header[data-testid="stHeader"] {
            background: transparent;
            border-bottom: none;
        }
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        [data-testid="stMainMenu"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }
        [data-testid="stDecoration"] { display: none; }

        .block-container {
            padding-top: 1.15rem;
            padding-bottom: 2.5rem;
            padding-left: 1.85rem;
            padding-right: 1.85rem;
            max-width: 100% !important;
            transition: padding 200ms var(--ease-ui);
        }
        @media (max-width: 900px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
        }

        /* 1. Rapatkan ruang kosong di atas kartu Navya Satya */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
            transition: width 220ms var(--ease-ui), min-width 220ms var(--ease-ui);
        }
        section[data-testid="stSidebar"] > div {
            padding-top: 0.25rem !important;
            padding-left: 0.95rem;
            padding-right: 0.95rem;
        }
        [data-testid="stSidebarHeader"] {
            height: 2.35rem !important;
            min-height: 2.35rem !important;
            padding: 0.4rem 0.75rem 0 0.75rem !important;
            margin-bottom: 0 !important;
        }
        [data-testid="stSidebarUserContent"] {
            padding-top: 0.35rem !important;
        }

        /* 2. Lebar 286px hanya berlaku saat sidebar TERBUKA */
        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: 286px !important;
            min-width: 286px !important;
        }

        /* 3. Saat panah << ditekan (TERTUTUP), sidebar jadi 0px penuh tanpa ruang kosong */
        section[data-testid="stSidebar"][aria-expanded="false"] {
            width: 0px !important;
            min-width: 0px !important;
            max-width: 0px !important;
            margin-left: 0px !important;
            border-right: none !important;
            overflow: hidden !important;
        }

        /* 4. Saat sidebar tertutup, konten melebar penuh ala fullscreen & tidak ketindih panah >> */
        section[data-testid="stSidebar"][aria-expanded="false"] ~ section[data-testid="stMain"] .block-container,
        section[data-testid="stSidebar"][aria-expanded="false"] ~ div .block-container {
            max-width: 100% !important;
            padding-left: 3.5rem !important;
            padding-right: 2rem !important;
            padding-top: 1.25rem !important;
        }

        /* 5. Gaya tombol panah >> saat sidebar tertutup */
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"] {
            top: 0.9rem !important;
            left: 0.75rem !important;
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-radius: 10px !important;
            box-shadow: 0 4px 12px rgba(2, 6, 23, 0.5) !important;
            z-index: 999 !important;
        }

        h1, h2, h3, h4 {
            font-family: var(--font-sans) !important;
            color: var(--ink-primary) !important;
            letter-spacing: -0.02em;
        }
        .stCaption, [data-testid="stCaptionContainer"] p {
            color: var(--ink-muted) !important;
            font-size: 0.84rem !important;
        }

        /* Tombol Sekunder & Utama Command Center */
        .stButton > button, .stDownloadButton > button {
            font-family: var(--font-sans);
            font-weight: 600;
            font-size: 0.86rem;
            line-height: 1.25;
            white-space: normal;
            border-radius: var(--radius-md);
            border: 1px solid var(--border-subtle);
            background-color: var(--bg-surface);
            color: var(--ink-primary);
            padding: 0.45rem 0.85rem;
            min-height: 41px;
            box-shadow: 0 2px 6px rgba(2, 6, 23, 0.28);
            transition: all 150ms var(--ease-ui);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: var(--bg-surface-elevated);
            border-color: var(--accent-emerald);
            color: #FFFFFF;
            box-shadow: 0 0 14px rgba(16, 185, 129, 0.2);
            transform: translateY(-1px);
        }
        .stButton > button:active, .stDownloadButton > button:active {
            transform: translateY(0px);
        }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
            outline: 2px solid var(--accent-emerald);
            outline-offset: 2px;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #10B981 0%, #059669 100%);
            border: 1px solid #34D399;
            color: #052E16;
            font-weight: 700;
            box-shadow: 0 4px 14px rgba(16, 185, 129, 0.28);
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #34D399 0%, #10B981 100%);
            border-color: #6EE7B7;
            color: #022C22;
            box-shadow: 0 6px 18px rgba(16, 185, 129, 0.42);
        }

        /* Input, Select, Uploader & Code Block */
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="select"] > div,
        .stTextArea textarea,
        [data-testid="stChatInput"] > div {
            background-color: #0F172A !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            color: #F8FAFC !important;
            font-size: 0.89rem !important;
            min-height: 41px;
        }
        div[data-baseweb="input"] input,
        div[data-baseweb="base-input"] input,
        .stNumberInput input,
        .stTextInput input,
        .stTextArea textarea {
            color: #F8FAFC !important;
            -webkit-text-fill-color: #F8FAFC !important;
            caret-color: #10B981 !important;
        }
        div[data-baseweb="input"] input::placeholder,
        .stTextArea textarea::placeholder {
            color: #64748B !important;
            -webkit-text-fill-color: #64748B !important;
        }
        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within,
        .stTextArea textarea:focus,
        [data-testid="stChatInput"] > div:focus-within {
            border-color: var(--accent-emerald) !important;
            box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.22) !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #0F172A !important;
            border: 1.5px dashed var(--border-strong) !important;
            border-radius: var(--radius-lg) !important;
            color: #CBD5E1 !important;
        }
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small {
            color: #CBD5E1 !important;
        }
        [data-testid="stCode"], pre {
            background-color: #0F172A !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-lg) !important;
            color: var(--ink-primary) !important;
        }

        /* Navigasi Sidebar */
        section[data-testid="stSidebar"] .st-key-ns_nav {
            gap: 6px !important;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button {
            justify-content: flex-start !important;
            text-align: left !important;
            background: rgba(30, 41, 59, 0.72);
            border: 1px solid var(--border-subtle);
            box-shadow: none;
            color: var(--ink-secondary);
            font-weight: 600;
            font-size: 0.91rem;
            padding: 0 14px;
            min-height: 41px;
            border-radius: var(--radius-md);
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button:hover {
            background: var(--bg-surface-elevated);
            border-color: var(--accent-emerald);
            color: var(--ink-primary);
            transform: none;
        }
        section[data-testid="stSidebar"] .st-key-ns_nav .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.22) 0%, rgba(5, 150, 105, 0.14) 100%);
            border: 1px solid var(--accent-emerald);
            color: #6EE7B7;
            font-weight: 700;
            box-shadow: 0 0 16px rgba(16, 185, 129, 0.2);
        }

        /* Tabs Command Center */
        div[data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid var(--border-subtle);
            margin-bottom: 10px;
        }
        button[data-baseweb="tab"] {
            font-family: var(--font-sans) !important;
            font-size: 0.91rem !important;
            font-weight: 600 !important;
            color: var(--ink-muted) !important;
            padding: 9px 16px !important;
            border-radius: 8px 8px 0 0 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #34D399 !important;
            border-bottom-color: #10B981 !important;
            background: rgba(16, 185, 129, 0.08) !important;
        }

        /* Kartu Permukaan #1E293B Border #334155 Radius 12px */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-lg) !important;
            box-shadow: var(--shadow-card) !important;
            padding: 16px 18px 18px 18px !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] > div {
            padding-bottom: 4px !important;
        }

        /* Gelembung Chat */
        [data-testid="stChatMessage"] {
            background-color: #162032 !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-lg) !important;
            padding: 13px 16px !important;
            margin-bottom: 10px !important;
        }
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li {
            font-size: 0.94rem !important;
            line-height: 1.6 !important;
            color: var(--ink-primary) !important;
        }

        [data-testid="stDataFrame"], .stTable {
            font-variant-numeric: tabular-nums;
            border-radius: var(--radius-lg);
            font-size: 0.87rem !important;
        }

        ::-webkit-scrollbar { width: 7px; height: 7px; }
        ::-webkit-scrollbar-track { background: #0B1120; }
        ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: #475569; }

        /* ---------------- Komponen Command Center ---------------- */
        .ns-brand {
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 10px 12px;
            margin-bottom: 12px;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-glow-active);
        }
        .ns-brand-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--ink-primary);
            line-height: 1.15;
        }
        .ns-brand-sub {
            font-size: 0.74rem;
            font-weight: 600;
            color: #34D399;
            line-height: 1.25;
            margin-top: 2px;
            letter-spacing: 0.02em;
        }

        .ns-page-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            padding: 2px 2px 12px 2px;
            margin-bottom: 14px;
            border-bottom: 1px solid var(--border-subtle);
        }
        .ns-breadcrumb {
            font-family: var(--font-mono);
            font-size: 0.76rem;
            font-weight: 600;
            color: #34D399;
            margin-bottom: 4px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .ns-page-title {
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            color: var(--ink-primary) !important;
            line-height: 1.15 !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        .ns-page-desc {
            font-size: 0.89rem;
            color: var(--ink-secondary);
            font-weight: 400;
            margin: 4px 0 0 0 !important;
            line-height: 1.45;
        }
        .ns-header-meta {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 8px;
            flex-wrap: wrap;
            flex-shrink: 0;
        }
        @media (max-width: 1180px) {
            .ns-page-header { flex-direction: column; align-items: flex-start; }
            .ns-header-meta { justify-content: flex-start; }
        }

        .ns-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.79rem;
            font-weight: 600;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            color: var(--ink-primary);
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }
        .ns-pill-mono {
            font-family: var(--font-mono);
            font-size: 0.76rem;
        }
        .ns-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }

        /* Global Status Banner Dinamis */
        .ns-global-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 14px;
            padding: 14px 18px;
            border-radius: var(--radius-lg);
            border: 1px solid;
            margin-bottom: 16px;
            transition: all 200ms var(--ease-ui);
        }
        .ns-global-banner-left { display: flex; align-items: center; gap: 13px; }
        .ns-global-banner-title { font-size: 1rem; font-weight: 700; line-height: 1.3; color: var(--ink-primary); }
        .ns-global-banner-sub { font-size: 0.85rem; font-weight: 500; color: var(--ink-secondary); margin-top: 2px; }
        .ns-global-banner-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

        .ns-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-family: var(--font-mono);
            font-size: 0.76rem;
            font-weight: 700;
            padding: 4px 11px;
            border-radius: 999px;
            border: 1px solid;
            letter-spacing: 0.04em;
            white-space: nowrap;
        }

        /* Kartu KPI Dark Mode */
        .ns-stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 14px;
            margin-bottom: 16px;
        }
        .ns-stat-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid var(--accent-emerald);
            border-radius: var(--radius-lg);
            padding: 16px 18px;
            box-shadow: var(--shadow-card);
            transition: transform 160ms var(--ease-ui), box-shadow 160ms var(--ease-ui), border-color 160ms var(--ease-ui);
        }
        .ns-stat-card:hover {
            transform: translateY(-2px);
            border-color: var(--accent-emerald);
            box-shadow: 0 10px 26px rgba(2, 6, 23, 0.45), 0 0 18px rgba(16, 185, 129, 0.14);
        }
        .ns-stat-label {
            font-size: 0.86rem;
            color: var(--ink-secondary);
            font-weight: 600;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
        }
        .ns-stat-pin {
            font-family: var(--font-mono);
            font-size: 0.73rem;
            font-weight: 700;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 2px 8px;
            border-radius: 999px;
        }
        .ns-stat-value-row { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
        .ns-stat-num { display: flex; align-items: baseline; gap: 6px; }
        .ns-stat-value {
            font-family: var(--font-mono);
            font-size: 2.15rem;
            font-weight: 700;
            line-height: 1.05;
            color: var(--ink-primary);
            font-variant-numeric: tabular-nums;
        }
        .ns-stat-unit { font-size: 0.92rem; color: var(--ink-muted); font-weight: 600; }
        .ns-stat-tag {
            font-size: 0.76rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            border: 1px solid;
            white-space: nowrap;
        }
        .ns-stat-delta {
            font-size: 0.81rem;
            font-weight: 500;
            color: var(--ink-muted);
            margin-top: 8px;
            font-variant-numeric: tabular-nums;
        }
        .ns-kpi-spark {
            margin-top: 10px;
            height: 36px;
            width: 100%;
            overflow: hidden;
            border-radius: 6px;
        }
        .ns-kpi-spark svg {
            display: block;
            width: 100%;
            height: 36px;
        }
        .ns-summary-grid {
            display: flex;
            flex-direction: column;
            gap: 8px;
            font-size: 0.84rem;
        }
        .ns-summary-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 7px 10px;
            background: #0F172A;
            border: 1px solid #334155;
            border-radius: 9px;
        }
        .ns-summary-key {
            color: var(--ink-muted);
            font-weight: 600;
        }
        .ns-summary-val {
            font-family: var(--font-mono);
            font-size: 0.79rem;
            font-weight: 700;
            color: var(--ink-primary);
            text-align: right;
        }

        /* Header Panel Internal */
        .ns-panel {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 16px 18px;
            box-shadow: var(--shadow-card);
            margin-bottom: 14px;
        }
        .ns-panel-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 10px;
            margin-bottom: 12px;
            border-bottom: 1px solid var(--border-subtle);
        }
        .ns-panel-title { font-size: 1rem; font-weight: 700; color: var(--ink-primary); margin: 0; }
        .ns-panel-meta {
            font-family: var(--font-mono);
            font-size: 0.75rem;
            font-weight: 700;
            color: #34D399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 3px 10px;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }

        /* Tombol Kontak Darurat */
        .ns-emg-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }
        .ns-emg-btn {
            display: flex;
            flex-direction: column;
            gap: 6px;
            padding: 13px 15px;
            border-radius: var(--radius-lg);
            background: #0F172A;
            border: 1px solid var(--border-subtle);
            color: var(--ink-primary);
            text-decoration: none !important;
            transition: all 150ms var(--ease-ui);
            cursor: pointer;
        }
        .ns-emg-btn:hover {
            background: var(--bg-surface-elevated);
            border-color: var(--accent-red);
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(239, 68, 68, 0.22);
        }
        .ns-emg-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--ink-primary);
        }
        .ns-emg-num {
            font-family: var(--font-mono);
            font-size: 0.88rem;
            font-weight: 700;
            padding: 2px 10px;
            border-radius: 999px;
            background: #EF4444;
            color: #FFFFFF;
        }
        .ns-emg-role {
            font-size: 0.8rem;
            font-weight: 400;
            color: var(--ink-muted);
            line-height: 1.4;
        }

        /* Kotak Status Prediksi AI */
        .ns-status-box {
            border-radius: var(--radius-lg);
            border: 1px solid;
            padding: 14px 16px;
            margin-bottom: 14px;
        }
        .ns-status-top { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 4px 10px; }
        .ns-status-name { font-size: 1.08rem; font-weight: 700; line-height: 1.25; display: inline-flex; align-items: center; gap: 8px; }
        .ns-status-conf { font-family: var(--font-mono); font-size: 0.88rem; font-weight: 700; font-variant-numeric: tabular-nums; }
        .ns-status-desc { font-size: 0.85rem; font-weight: 400; color: var(--ink-secondary); margin-top: 6px; line-height: 1.5; }

        /* Bar Probabilitas 4 Kelas */
        .ns-prob-list { display: flex; flex-direction: column; gap: 9px; margin-bottom: 14px; }
        .ns-prob-row { display: grid; grid-template-columns: 82px 1fr 54px; align-items: center; gap: 10px; font-size: 0.84rem; font-weight: 600; }
        .ns-prob-label { color: var(--ink-secondary); }
        .ns-prob-track { height: 8px; background: #0F172A; border: 1px solid var(--border-subtle); border-radius: 999px; overflow: hidden; }
        .ns-prob-fill { height: 100%; border-radius: 999px; transition: width 220ms var(--ease-ui); }
        .ns-prob-val { font-family: var(--font-mono); font-size: 0.8rem; font-weight: 700; color: var(--ink-primary); text-align: right; font-variant-numeric: tabular-nums; }

        /* Cermin OLED 128x64 */
        .ns-hw-bezel {
            background: #020617;
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 14px 16px;
            color: #F8FAFC;
            margin-bottom: 8px;
            box-sizing: border-box;
        }
        .ns-oled-screen { background: #000814; border: 1px solid #1E3A8A; border-radius: 10px; overflow: hidden; font-family: var(--font-mono); margin-bottom: 12px; }
        .ns-oled-yellow {
            background: #0B1224;
            color: #FACC15 !important;
            font-size: 0.82rem;
            font-weight: 700;
            padding: 8px 12px;
            display: flex;
            justify-content: space-between;
            border-bottom: 1px dashed rgba(250, 204, 21, 0.35);
            letter-spacing: 0.03em;
        }
        .ns-oled-yellow span { color: #FACC15 !important; }
        .ns-oled-blue { color: #38BDF8 !important; font-size: 0.82rem; font-weight: 600; line-height: 1.65; padding: 10px 12px; font-variant-numeric: tabular-nums; }
        .ns-oled-blue div { color: #38BDF8 !important; }
        .ns-act-row { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px 12px; font-size: 0.8rem; font-weight: 600; color: #E2E8F0 !important; }
        .ns-leds { display: flex; align-items: center; gap: 14px; }
        .ns-led-item { display: inline-flex; align-items: center; gap: 6px; font-family: var(--font-mono); font-size: 0.78rem; color: #E2E8F0 !important; }
        .ns-led-lamp { width: 11px; height: 11px; border-radius: 50%; background: #334155; border: 1.5px solid #64748B; display: inline-block; }
        .ns-led-green-on { background: #10B981; border-color: #6EE7B7; box-shadow: 0 0 10px rgba(16, 185, 129, 0.9); }
        .ns-led-yellow-on { background: #F59E0B; border-color: #FDE68A; box-shadow: 0 0 10px rgba(245, 158, 11, 0.9); }
        .ns-led-red-on { background: #EF4444; border-color: #FECACA; box-shadow: 0 0 11px rgba(239, 68, 68, 0.95); }
        @keyframes ns-led-blink { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0.25; } }
        .ns-led-blink { animation: ns-led-blink 0.55s steps(1, end) infinite; }

        /* Tabel Dark Mode */
        .ns-table-wrap { width: 100%; max-width: 100%; overflow-x: auto; }
        .ns-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; line-height: 1.5; font-variant-numeric: tabular-nums; table-layout: auto; }
        .ns-table th { text-align: left; font-weight: 700; color: var(--ink-primary); background: #0F172A; padding: 9px 10px; border-bottom: 1px solid var(--border-subtle); white-space: nowrap; }
        .ns-table td { padding: 9px 10px; color: var(--ink-secondary); border-bottom: 1px solid #263349; vertical-align: top; white-space: normal; word-break: break-word; }
        .ns-table tr:nth-child(even) td { background: rgba(15, 23, 42, 0.45); }
        .ns-table tr:last-child td { border-bottom: none; }
        .ns-table td.ns-mono { font-family: var(--font-mono); font-size: 0.8rem; font-weight: 600; white-space: nowrap; color: #38BDF8; }
        .ns-table td.ns-num { font-family: var(--font-mono); font-size: 0.82rem; font-weight: 600; text-align: right; white-space: nowrap; color: var(--ink-primary); }

        /* Empty State & Disclaimer */
        .ns-empty-state {
            background: #0F172A;
            border: 1px dashed var(--border-strong);
            border-radius: var(--radius-lg);
            padding: 18px 20px;
            margin: 4px 0 8px 0;
            text-align: left;
            box-sizing: border-box;
        }
        .ns-empty-title { font-size: 0.98rem; font-weight: 700; color: #34D399; margin-bottom: 6px; }
        .ns-empty-body { font-size: 0.88rem; color: var(--ink-secondary); line-height: 1.58; max-width: 66ch; }

        .ns-disclaimer {
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.28);
            border-radius: var(--radius-lg);
            padding: 12px 14px;
            font-size: 0.82rem;
            font-weight: 500;
            color: var(--ink-secondary);
            line-height: 1.5;
            margin-top: 8px;
        }

        .ns-side-box {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 11px 13px;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--ink-secondary);
            margin-top: 10px;
            margin-bottom: 12px;
        }
        .ns-side-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 4px 0; }
        .ns-side-val { font-family: var(--font-mono); font-size: 0.76rem; font-weight: 700; color: #34D399; font-variant-numeric: tabular-nums; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, pills_html: str = "", breadcrumb: str = "Navya Satya") -> None:
    render_html(
        f"""
        <div class="ns-page-header">
            <div>
                <div class="ns-breadcrumb">{breadcrumb} / {title}</div>
                <h1 class="ns-page-title">{title}</h1>
                <p class="ns-page-desc">{subtitle}</p>
            </div>
            <div class="ns-header-meta">{pills_html}</div>
        </div>
        """
    )


def status_pill(label: str, dot_color: Optional[str] = None, mono: bool = False) -> str:
    dot_html = f'<span class="ns-dot" style="background:{dot_color};"></span>' if dot_color else ""
    cls = "ns-pill ns-pill-mono" if mono else "ns-pill"
    return f'<span class="{cls}">{dot_html}{label}</span>'


def semantic_badge(label: str, color: str, bg_tint: str, border_tint: str) -> str:
    return (
        f'<span class="ns-badge" style="color:{color};background:{bg_tint};border-color:{border_tint};'
        f'box-shadow:0 0 12px {bg_tint};">'
        f'<span class="ns-dot" style="background:{color};"></span>{label}</span>'
    )


def render_hardware_mirror_html(
    *,
    temperature_c: Optional[float],
    humidity_pct: Optional[float],
    gas_adc: Optional[float],
    class_id: Optional[int],
    confidence: Optional[float],
    is_waiting: bool,
) -> str:
    """Merender cermin OLED 128x64 kuning-biru + 3 LED + Buzzer."""
    if is_waiting or class_id is None or class_id not in ALERT_CLASSES:
        status_code = WAITING_STATUS["short_code"]
        pred_text = "TIMEOUT >10s"
        buzzer_label = "Buzzer: Mati"
        g_cls = "ns-led-lamp"
        y_cls = "ns-led-lamp"
        r_cls = "ns-led-lamp"
    else:
        spec = ALERT_CLASSES[class_id]
        status_code = spec.short_code
        conf_pct = f"{int(round((confidence or 0.0) * 100))}%"
        pred_text = f"{spec.pred_command}  CONF {conf_pct}"
        buzzer_label = f"Buzzer: {spec.buzzer_state}"
        g_cls = "ns-led-lamp ns-led-green-on" if class_id == 0 else "ns-led-lamp"
        y_cls = "ns-led-lamp ns-led-yellow-on" if class_id == 1 else "ns-led-lamp"
        if class_id == 2:
            r_cls = "ns-led-lamp ns-led-red-on"
        elif class_id == 3:
            r_cls = "ns-led-lamp ns-led-red-on ns-led-blink"
        else:
            r_cls = "ns-led-lamp"

    t_str = f"{temperature_c:.1f}C" if temperature_c is not None else "--.-C"
    h_str = f"{humidity_pct:.0f}%" if humidity_pct is not None else "--%"
    g_str = f"{int(round(gas_adc)):4d}" if gas_adc is not None else "----"

    return "".join(
        line.strip()
        for line in f"""
        <div class="ns-hw-bezel">
            <div class="ns-oled-screen">
                <div class="ns-oled-yellow">
                    <span>NAVYA SATYA</span>
                    <span>{status_code}</span>
                </div>
                <div class="ns-oled-blue">
                    <div>T: {t_str} &nbsp;&nbsp; H: {h_str}</div>
                    <div>GAS ADC: {g_str} / 4095</div>
                    <div>{pred_text}</div>
                </div>
            </div>
            <div class="ns-act-row">
                <div class="ns-leds">
                    <span class="ns-led-item"><span class="{g_cls}"></span>H G23</span>
                    <span class="ns-led-item"><span class="{y_cls}"></span>K G19</span>
                    <span class="ns-led-item"><span class="{r_cls}"></span>M G18</span>
                </div>
                <span style="font-family:var(--font-mono);font-size:0.78rem;color:#E2E8F0;">{buzzer_label}</span>
            </div>
        </div>
        """.splitlines()
        if line.strip()
    )


def plotly_base_layout(height: int = 340) -> Dict:
    return {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, sans-serif", "color": "#CBD5E1", "size": 12.5},
        "margin": {"l": 52, "r": 52, "t": 24, "b": 42},
        "hovermode": "x unified",
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 12.5, "color": "#F8FAFC"},
        },
    }
