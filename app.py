"""
Streamlit Web UI for the B2B Lead Mining & Information Scraping Tool.

Usage:
    streamlit run app.py
"""

import io
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
import streamlit as st

# --- Page config (must be first Streamlit call) ---
st.set_page_config(
    page_title="B2B Lead Mining System",
    page_icon="🎯",
    layout="wide",
)

# --- Imports from core pipeline modules ---
from config import (
    SEARCH_REGION,
    MIN_RELEVANCE_SCORE,
    MAX_WORKERS,
    _REGION_MAP,
)
from dork_gen import generate_dorks
from search_engine import search_dorks
from scraper import scrape_company_site
from analyzer import analyze_intent
from extractor import extract_contacts
from exporter import export_to_csv, deduplicate_leads


def _set_env_vars(api_key: str, base_url: str, model: str):
    """Set OpenAI environment variables from sidebar inputs."""
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url
    if model:
        os.environ["OPENAI_MODEL"] = model


# =============================================================================
#  Sidebar — Configuration
# =============================================================================

with st.sidebar:
    st.title("⚙️ Configuration")

    st.subheader("🔑 API Settings")
    api_key = st.text_input(
        "OpenAI / DeepSeek API Key",
        type="password",
        value=os.environ.get("OPENAI_API_KEY", ""),
        help="Your OpenAI or DeepSeek API key. Leave empty for dry-run mode.",
    )
    base_url = st.text_input(
        "API Base URL",
        value=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="Change to https://api.deepseek.com/v1 for DeepSeek.",
    )
    model = st.text_input(
        "Model Name",
        value=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        help="e.g. gpt-4o-mini, deepseek-chat, etc.",
    )

    st.divider()

    st.subheader("🔍 Search & Scraping")
    workers = st.slider(
        "Concurrent Workers",
        min_value=1,
        max_value=20,
        value=MAX_WORKERS,
        help="Number of sites to scrape simultaneously.",
    )
    region_code = st.selectbox(
        "Target Market Region",
        options=list(_REGION_MAP.keys()),
        index=list(_REGION_MAP.keys()).index(SEARCH_REGION) if SEARCH_REGION in _REGION_MAP else 0,
        format_func=lambda r: f"{r} ({_REGION_MAP[r][1].upper()})",
        help="Search results are localized to this region.",
    )

    st.divider()

    st.subheader("📊 Scoring Threshold")
    score_threshold = st.slider(
        "Minimum Relevance Score",
        min_value=1,
        max_value=10,
        value=MIN_RELEVANCE_SCORE,
        help="Companies scoring below this are discarded.",
    )

    st.divider()
    st.caption("Built with Streamlit + curl_cffi + OpenAI")
    st.caption(f"Core version: search_engine v2 (Google + DDG fallback)")


# =============================================================================
#  Main Interface
# =============================================================================

st.title("🎯 B2B 潜在客户自动化挖掘系统")
st.caption(
    "输入客户画像 → AI 生成搜索指令 → 全网搜索企业网站 → "
    "LLM 智能评分 → 提取联系方式 → 导出报表"
)

# --- Input row ---
col1, col2 = st.columns([3, 1])
with col1:
    profile = st.text_area(
        "📝 Customer Profile (客户画像)",
        placeholder=(
            "e.g. Manufacturers of optics and photonics equipment "
            "looking for custom CNC machined housings"
        ),
        height=100,
        label_visibility="collapsed",
    )
with col2:
    st.markdown("")
    st.markdown("")
    start_button = st.button("🚀 开始挖掘", type="primary", use_container_width=True)
    dry_run = st.checkbox("Dry-run (仅搜索不分析)", value=False)


# =============================================================================
#  Pipeline execution
# =============================================================================

if start_button:
    if not profile.strip():
        st.error("Please enter a customer profile description.")
        st.stop()

    _set_env_vars(api_key, base_url, model)

    # ---- STEP 1: Generate Dorks ----
    with st.status("Step 1/5: Generating Google Dorks via LLM ...", expanded=True) as status1:
        dorks = []
        if not api_key and not dry_run:
            status1.update(label="⚠️ No API key — using built-in fallback dorks.", state="running")
        try:
            if api_key:
                dorks = generate_dorks(profile)
            else:
                from main import _FALLBACK_DORKS
                dorks = _FALLBACK_DORKS
                st.info("No API key provided. Using pre-built fallback dorks for demonstration.")
        except Exception as e:
            status1.update(label=f"❌ Dork generation failed: {e}", state="error")
            st.stop()

        st.write(f"**{len(dorks)} search queries generated:**")
        for i, d in enumerate(dorks, 1):
            st.caption(f"{i}. `{d[:120]}{'...' if len(d) > 120 else ''}`")
        status1.update(label=f"✓ Step 1 Complete — {len(dorks)} Dorks generated", state="complete")
        time.sleep(0.3)

    # ---- STEP 2: Search & Collect URLs ----
    with st.status("Step 2/5: Searching Google for target URLs ...", expanded=True) as status2:
        urls = search_dorks(dorks, region=region_code)
        if not urls:
            status2.update(label="⚠️ No URLs found. Try a different profile or region.", state="error")
            st.stop()
        st.write(f"**{len(urls)} unique company URLs collected**")
        status2.update(label=f"✓ Step 2 Complete — {len(urls)} URLs found", state="complete")
        time.sleep(0.3)

    if dry_run:
        with st.status("Dry-run complete", state="complete"):
            st.write("### Collected URLs (preview)")
            st.dataframe(
                pd.DataFrame({"URL": urls}),
                use_container_width=True,
                hide_index=True,
            )
        st.balloons()
        st.stop()

    # ---- STEP 3: Scrape & Analyze (concurrent) ----
    total_urls = len(urls)
    qualified_leads: list[dict] = []
    lock = threading.Lock()
    completed_count = 0

    progress_bar = st.progress(0, text=f"Scraping & Analyzing 0/{total_urls} sites ...")
    log_container = st.empty()

    def process_site(url: str) -> dict | None:
        """Scrape + analyze a single site."""
        scraped = scrape_company_site(url)
        if not scraped.get("text"):
            return None
        try:
            result = analyze_intent(url, scraped["text"])
        except Exception:
            return None
        if result is None:
            return None
        score = result.get("score", 0)
        if score < score_threshold:
            return None
        contacts = extract_contacts(scraped["text"])
        return {
            "url": url,
            "score": score,
            "intent_analysis": result.get("intent_analysis", ""),
            "emails": contacts.get("emails", []),
            "phones": contacts.get("phones", []),
            "has_high_value_contact": contacts.get("has_high_value_contact", False),
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(process_site, url): url for url in urls}
        for future in as_completed(future_map):
            url = future_map[future]
            try:
                lead = future.result()
            except Exception:
                lead = None

            with lock:
                completed_count += 1
                if lead:
                    qualified_leads.append(lead)

            # Update progress from main thread (safe)
            pct = min(completed_count / total_urls, 1.0)
            progress_bar.progress(
                pct,
                text=f"Scraping & Analyzing {completed_count}/{total_urls} sites "
                     f"({len(qualified_leads)} qualified so far) ...",
            )

    progress_bar.progress(1.0, text=f"✓ Step 3 Complete — {len(qualified_leads)} qualified leads")
    log_container.empty()
    time.sleep(0.3)

    # ---- STEP 4: Dedup ----
    with st.status("Step 4/5: Deduplicating leads by domain ...", expanded=False) as status4:
        qualified_leads = deduplicate_leads(qualified_leads)
        st.write(f"{len(qualified_leads)} unique companies after dedup.")
        status4.update(label=f"✓ Step 4 Complete — {len(qualified_leads)} unique leads", state="complete")
        time.sleep(0.3)

    # ---- STEP 5: Export ----
    with st.status("Step 5/5: Preparing results ...", expanded=False) as status5:
        if not qualified_leads:
            status5.update(label="⚠️ No qualified leads found.", state="error")
            st.warning("Try lowering the score threshold or broadening the profile description.")
            st.stop()

        # Build DataFrame
        rows = []
        for lead in qualified_leads:
            rows.append({
                "Company URL": lead["url"],
                "Relevance Score": lead["score"],
                "Intent Analysis": lead["intent_analysis"],
                "Emails": "; ".join(lead.get("emails", [])),
                "Phones": "; ".join(lead.get("phones", [])),
                "High Value Contact": lead.get("has_high_value_contact", False),
            })
        df = pd.DataFrame(rows)
        df.sort_values("Relevance Score", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Save to session state for download
        st.session_state["results_df"] = df
        st.session_state["results_count"] = len(qualified_leads)

        # Generate CSV bytes
        csv_buffer = io.BytesIO()
        df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
        st.session_state["csv_data"] = csv_buffer.getvalue()

        status5.update(label=f"✓ Step 5 Complete — Ready!", state="complete")

    # ---- Results Display ----
    st.success(f"🎉 Pipeline complete! Found **{len(qualified_leads)}** qualified leads.")
    st.balloons()

    st.subheader("📋 Qualified Leads")
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Company URL": st.column_config.LinkColumn("Company URL"),
            "Relevance Score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=10, format="%d/10"
            ),
            "High Value Contact": st.column_config.CheckboxColumn("Priority Contact"),
        },
    )

    # Download button
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button(
        label="📥 Download CSV Report",
        data=st.session_state["csv_data"],
        file_name=f"b2b_leads_{timestamp}.csv",
        mime="text/csv",
        type="primary",
    )

    # Summary metrics
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Leads", len(qualified_leads))
    col_b.metric("Avg Score", f"{df['Relevance Score'].mean():.1f}/10" if len(df) > 0 else "N/A")
    col_c.metric(
        "Priority Contacts",
        int(df["High Value Contact"].sum()) if "High Value Contact" in df.columns else 0,
    )


# =============================================================================
#  Empty-state instructions (shown before first run)
# =============================================================================

if not start_button:
    st.divider()
    st.info(
        """
        **👈 How to use:**
        1. Enter your API key in the sidebar (or leave empty for dry-run demo).
        2. Describe your target customer profile in the text box above.
        3. Select the target market region.
        4. Click **"开始挖掘"** to start the pipeline.

        The system will automatically generate search queries, discover company websites,
        analyze their import/sourcing intent using AI, and extract public contact information.
        """
    )
