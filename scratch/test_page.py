import streamlit as st
import streamlit.components.v1 as components
import textwrap

st.set_page_config(layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {
    max-width: 100% !important;
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}
</style>
""", unsafe_allow_html=True)

st.title("Test Wide Page")

col_left, col_center, col_right = st.columns([0.28, 0.38, 0.34], gap="medium")

with col_left:
    st.markdown('<div style="background: white; border: 1px solid #E2E8F0; padding: 20px; border-radius: 12px;">', unsafe_allow_html=True)
    st.subheader("Transaction Input")
    st.number_input("Amount", value=120.0)
    st.selectbox("Type", ["PAYMENT", "TRANSFER"])
    st.button("Check Transaction", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_center:
    svg_html = """
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      body { margin: 0; background: #080F1C; font-family: sans-serif; overflow: hidden; }
      .card { background: #080F1C; border: 1px solid #1E293B; border-radius: 12px; padding: 14px; color: white; }
    </style>
    </head>
    <body>
      <div class="card">
        <div style="color: #22D3EE; font-weight: bold; margin-bottom: 8px;">FINANCIAL TRANSACTION GRAPH & ROUTING</div>
        <svg viewBox="0 0 500 300" width="100%" height="280">
          <rect width="500" height="300" fill="#0A1322" rx="8"/>
          <circle cx="250" cy="150" r="40" fill="#22D3EE" opacity="0.4"/>
          <rect x="200" y="115" width="100" height="70" rx="8" fill="#0F213A" stroke="#22D3EE" stroke-width="2"/>
          <text x="250" y="155" fill="#FFFFFF" font-size="13" text-anchor="middle" font-weight="bold">CARD HUB</text>
        </svg>
      </div>
    </body>
    </html>
    """
    components.html(svg_html, height=350, scrolling=False)

with col_right:
    console_raw = """
<div style="background: #080F1C; border: 1px solid #22D3EE; border-radius: 10px; padding: 16px; color: #22D3EE; font-family: monospace;">
    <div style="font-weight: bold; margin-bottom: 6px;">⚡ FRAUD DETECTION ENGINE</div>
    <div style="color: #34D399;">[1/6] VALIDATING TRANSACTION inputs [COMPLETE]</div>
    <div style="color: #22D3EE;">[2/6] PREPARING MODEL features [RUNNING]</div>
</div>
"""
    st.markdown(textwrap.dedent(console_raw).strip(), unsafe_allow_html=True)

