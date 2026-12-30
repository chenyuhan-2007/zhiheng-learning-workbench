from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def inject_theme() -> None:
    """Inject the centralized pastoral theme and Chinese toolbar localization."""
    css_path = ASSETS_DIR / "theme.css"
    js_path = ASSETS_DIR / "zh_ui.js"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    js = js_path.read_text(encoding="utf-8")
    # A tiny same-origin component translates Streamlit's built-in toolbar and
    # menus without hiding them or relying on remote resources.
    html(f"<script>{js}</script>", height=0, width=0)
