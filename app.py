"""
Skylark Drones - Monday.com Business Intelligence Agent
Streamlit Frontend Application
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any

from backend.config import (
    OPENAI_API_KEY,
    OPENAI_MODEL,
    MONDAY_API_KEY,
    WORK_ORDER_BOARD_ID,
    DEAL_FUNNEL_BOARD_ID
)
from backend.monday_client import get_live_boards_data, clear_cache
from backend.data_resilience import get_normalized_datasets
from backend.analytics_engine import (
    calculate_pipeline_metrics,
    calculate_work_order_metrics,
    get_cross_board_synthesis,
    format_currency_inr
)
from backend.agent import run_agent_query, generate_leadership_briefing

# Page Configuration
st.set_page_config(
    page_title="Skylark Drones | Executive BI Agent",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    /* Metric Cards */
    .metric-container {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .metric-title {
        color: #94A3B8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .metric-value {
        color: #F8FAFC;
        font-size: 1.65rem;
        font-weight: 700;
    }
    .metric-sub {
        color: #38BDF8;
        font-size: 0.8rem;
        margin-top: 4px;
    }
    /* Badges */
    .badge-live {
        background-color: #065F46;
        color: #34D399;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-sync {
        background-color: #1E3A8A;
        color: #60A5FA;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
    }
    .status-card {
        background-color: #1E293B;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
        border-left: 4px solid #10B981;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "briefing_text" not in st.session_state:
    st.session_state.briefing_text = None

# Sidebar Configuration - Clean & Executive (No Credentials Exposed)
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1508614589041-895b88991e3e?w=200&auto=format&fit=crop&q=80", width=180)
    st.title("🚁 System Cockpit")
    
    st.markdown("""
    <div class="status-card">
        <div style="color:#10B981; font-weight:600; font-size:0.85rem;">● SYSTEM OPERATIONAL</div>
        <div style="color:#94A3B8; font-size:0.75rem;">Monday.com REST API Connected</div>
        <div style="color:#94A3B8; font-size:0.75rem;">LangChain BI Engine Active</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📋 Connected Boards")
    st.markdown(f"- **Work Orders**: `Board #{WORK_ORDER_BOARD_ID}`\n- **Deal Funnel**: `Board #{DEAL_FUNNEL_BOARD_ID}`")

    st.subheader("🧠 Model Selection")
    model_choice = st.selectbox("AI Intelligence Model", ["gpt-4o-mini", "gpt-4o"], index=0)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Sync Live Monday Data", use_container_width=True):
        clear_cache()
        st.success("Refreshed live Monday.com boards cache!")
        st.rerun()

    st.markdown("---")
    st.caption("🚁 **Skylark Drones BI Agent** v2.0")
    st.caption("Enterprise Decision Cockpit")

# Fetch and Clean Board Data
@st.cache_data(ttl=300, show_spinner="Syncing live boards from Monday.com...")
def load_datasets():
    raw = get_live_boards_data()
    return get_normalized_datasets(raw)

try:
    datasets = load_datasets()
    wo_df = datasets["work_orders_df"]
    deals_df = datasets["deals_df"]
    pipe_m = calculate_pipeline_metrics(deals_df)
    wo_m = calculate_work_order_metrics(wo_df)
    synthesis = get_cross_board_synthesis(deals_df, wo_df)
    sync_time = datasets.get("fetched_at", "Just now")
    load_success = True
except Exception as e:
    st.error(f"⚠️ Failed to connect to Monday.com: {str(e)}")
    load_success = False
    wo_df, deals_df = pd.DataFrame(), pd.DataFrame()
    pipe_m, wo_m, synthesis = {}, {}, {}
    sync_time = "Error"

# App Header
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.title("🚁 Skylark Drones — Business Intelligence Agent")
    st.markdown("Dynamic conversational BI and executive decision cockpit powered by live **Monday.com** integrations.")
with col_head2:
    st.markdown(f"<div style='text-align:right;'><span class='badge-live'>● LIVE CONNECTED</span><br><span class='badge-sync'>Synced: {sync_time}</span></div>", unsafe_allow_html=True)

# Top KPI Summary Cards
if load_success:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Open Pipeline</div>
            <div class="metric-value">{pipe_m.get('total_open_pipeline_val_fmt', '₹0')}</div>
            <div class="metric-sub">{pipe_m.get('open_deals_count', 0)} Active Deals</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Weighted Pipeline</div>
            <div class="metric-value">{pipe_m.get('weighted_open_pipeline_val_fmt', '₹0')}</div>
            <div class="metric-sub">Prob. Adjusted</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Contracted TCV</div>
            <div class="metric-value">{wo_m.get('total_contract_value_fmt', '₹0')}</div>
            <div class="metric-sub">{wo_m.get('total_work_orders', 0)} Work Orders</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Billed Revenue</div>
            <div class="metric-value">{wo_m.get('total_billed_fmt', '₹0')}</div>
            <div class="metric-sub">{wo_m.get('billing_rate_pct', 0)}% Realized</div>
        </div>
        """, unsafe_allow_html=True)
    with c5:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Cash Collected</div>
            <div class="metric-value">{wo_m.get('total_collected_fmt', '₹0')}</div>
            <div class="metric-sub">{wo_m.get('collection_rate_pct', 0)}% of Billed</div>
        </div>
        """, unsafe_allow_html=True)
    with c6:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Pending AR</div>
            <div class="metric-value" style="color: #F87171;">{wo_m.get('total_ar_fmt', '₹0')}</div>
            <div class="metric-sub">{wo_m.get('stuck_count', 0)} Stuck Projects</div>
        </div>
        """, unsafe_allow_html=True)

# Main Navigation Tabs
tab_chat, tab_dash, tab_lead, tab_data = st.tabs([
    "💬 Executive AI Assistant",
    "📊 Executive BI Dashboard",
    "📋 Leadership Updates Hub",
    "🔍 Board Explorer & Quality Audit"
])

# ==========================================
# TAB 1: EXECUTIVE AI ASSISTANT (CHAT)
# ==========================================
with tab_chat:
    st.subheader("💬 Ask Founder-Level Business Questions")
    st.caption("Ask questions about pipeline health, sectoral performance, revenue realisations, or operational bottlenecks across Work Orders and Deals.")

    # Quick Suggestion Pills
    st.markdown("**⚡ Quick Founder Queries:**")
    qp1, qp2, qp3, qp4 = st.columns(4)
    with qp1:
        if st.button("🌱 How's our Renewables pipeline looking?", use_container_width=True):
            st.session_state.selected_prompt = "How is our pipeline looking for the Renewables sector this quarter?"
    with qp2:
        if st.button("⛏️ Mining Sector Revenue & Delivery", use_container_width=True):
            st.session_state.selected_prompt = "What is our total revenue, billing realization, and work order status in the Mining sector?"
    with qp3:
        if st.button("🚨 Stuck Projects & Financial Risk", use_container_width=True):
            st.session_state.selected_prompt = "Which work orders are stuck or paused in execution and what is their financial exposure?"
    with qp4:
        if st.button("💰 Cash Flow & Overdue AR", use_container_width=True):
            st.session_state.selected_prompt = "Give me a breakdown of our total Accounts Receivable (AR) and top overdue client accounts."

    # Render Chat History
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="🚁" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])
            if "tools" in msg and msg["tools"]:
                with st.expander("🛠️ Analytical Tools & Data Points Queried", expanded=False):
                    st.json(msg["tools"])

    # Chat Input Box
    prompt_input = st.chat_input("Ask a business intelligence question (e.g. 'How is BD owner performance on deal closures?')...")
    user_query = prompt_input or st.session_state.pop("selected_prompt", None)

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)

        with st.chat_message("assistant", avatar="🚁"):
            with st.spinner("Analyzing Monday.com boards and synthesizing business intelligence..."):
                response_data = run_agent_query(
                    user_query=user_query,
                    chat_history=st.session_state.chat_history[:-1],
                    openai_model=model_choice
                )
                
                answer = response_data.get("answer", "No response generated.")
                tools_used = response_data.get("tools_used", [])

                st.markdown(answer)

                if tools_used:
                    with st.expander("🛠️ Analytical Tools & Data Points Queried", expanded=False):
                        st.json(tools_used)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "tools": tools_used
        })

# ==========================================
# TAB 2: EXECUTIVE BI DASHBOARD
# ==========================================
with tab_dash:
    st.subheader("📊 Executive BI Visualizations & Macro Health")
    
    if load_success:
        r1_col1, r1_col2 = st.columns(2)
        
        with r1_col1:
            st.markdown("#### 🎯 Open Pipeline by Industry Sector")
            sec_df = pipe_m.get("sector_summary_df", pd.DataFrame())
            if not sec_df.empty:
                fig_sec = px.bar(
                    sec_df.head(7),
                    x="sector",
                    y=["total_value", "weighted_value"],
                    barmode="group",
                    labels={"value": "Amount (INR)", "sector": "Industry Sector", "variable": "Metric"},
                    title="Total vs Weighted Pipeline Value (INR)",
                    color_discrete_sequence=["#0284C7", "#38BDF8"]
                )
                fig_sec.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="#0F172A",
                    paper_bgcolor="#0F172A",
                    margin=dict(l=20, r=20, t=40, b=20),
                    legend=dict(title=None, orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_sec, use_container_width=True)

        with r1_col2:
            st.markdown("#### 🔄 Cross-Board Commercial & Cash Funnel")
            funnel_data = synthesis.get("funnel_stages", [])
            if funnel_data:
                f_df = pd.DataFrame(funnel_data)
                fig_funnel = px.funnel(
                    f_df,
                    x="amount",
                    y="stage",
                    title="Commercial Lifecycle: Pipeline → Contract → Billing → Collection",
                    color_discrete_sequence=["#38BDF8"]
                )
                fig_funnel.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="#0F172A",
                    paper_bgcolor="#0F172A",
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_funnel, use_container_width=True)

        r2_col1, r2_col2 = st.columns(2)

        with r2_col1:
            st.markdown("#### ⚙️ Work Order Operational Execution Status")
            exec_counts = wo_df["execution_status_category"].value_counts().reset_index()
            exec_counts.columns = ["Status", "Count"]
            fig_exec = px.pie(
                exec_counts,
                names="Status",
                values="Count",
                hole=0.45,
                color="Status",
                color_discrete_map={
                    "Completed": "#10B981",
                    "Ongoing": "#3B82F6",
                    "Stuck / Paused": "#EF4444",
                    "Not Started / Pending": "#F59E0B",
                    "Other": "#64748B"
                },
                title="Delivery Health Distribution across 176 Work Orders"
            )
            fig_exec.update_layout(
                template="plotly_dark",
                plot_bgcolor="#0F172A",
                paper_bgcolor="#0F172A",
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_exec, use_container_width=True)

        with r2_col2:
            st.markdown("#### 💵 Revenue vs Billed vs Collected by Sector")
            wo_sec_df = wo_m.get("wo_sector_summary_df", pd.DataFrame())
            if not wo_sec_df.empty:
                fig_rev = px.bar(
                    wo_sec_df.head(6),
                    x="sector",
                    y=["total_order_val", "total_billed", "total_collected"],
                    barmode="group",
                    labels={"value": "Amount (INR)", "sector": "Sector", "variable": "Revenue Stage"},
                    title="Work Order Value vs Billed Invoices vs Realized Cash",
                    color_discrete_sequence=["#6366F1", "#3B82F6", "#10B981"]
                )
                fig_rev.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="#0F172A",
                    paper_bgcolor="#0F172A",
                    margin=dict(l=20, r=20, t=40, b=20),
                    legend=dict(title=None, orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_rev, use_container_width=True)

        st.markdown("#### ⚠️ Top Overdue Accounts Receivable (Pending Cash Inflow)")
        top_ar = wo_m.get("top_ar_df", pd.DataFrame())
        if not top_ar.empty:
            st.dataframe(
                top_ar.style.format({
                    "accounts_receivable": "₹{:,.2f}",
                    "billed_value_incl_gst": "₹{:,.2f}",
                    "collected_amount_incl_gst": "₹{:,.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

# ==========================================
# TAB 3: LEADERSHIP UPDATES HUB
# ==========================================
with tab_lead:
    st.subheader("📋 1-Click Executive Leadership Briefing Generator")
    st.markdown("Prepare structured, data-backed updates for executive committee meetings, Board of Directors reviews, and founder weekly summaries.")

    c_b1, c_b2, c_b3 = st.columns([2, 1, 1])
    with c_b1:
        brief_type = st.selectbox(
            "Select Briefing Mode",
            [
                "Comprehensive Weekly Business Review (WBR)",
                "Financial & Accounts Receivable Deep-Dive",
                "Sales Pipeline & Commercial Win-Rate Report",
                "Operational Execution & Delivery Bottlenecks"
            ]
        )
    with c_b2:
        st.markdown("<br>", unsafe_allow_html=True)
        generate_btn = st.button("🚀 Generate Executive Update", use_container_width=True)

    if generate_btn:
        with st.spinner("Compiling cross-board analytics and generating leadership briefing..."):
            st.session_state.briefing_text = generate_leadership_briefing(
                briefing_type=brief_type
            )

    if st.session_state.briefing_text:
        st.markdown("---")
        st.markdown(st.session_state.briefing_text)
        
        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            st.download_button(
                "📥 Download Markdown Report",
                data=st.session_state.briefing_text,
                file_name="skylark_leadership_update.md",
                mime="text/markdown",
                use_container_width=True
            )
        with c_exp2:
            st.download_button(
                "📥 Download Plain Text Report",
                data=st.session_state.briefing_text,
                file_name="skylark_leadership_update.txt",
                mime="text/plain",
                use_container_width=True
            )

# ==========================================
# TAB 4: BOARD EXPLORER & DATA QUALITY AUDIT
# ==========================================
with tab_data:
    st.subheader("🔍 Monday.com Raw vs Resilient Data Explorer")
    
    if load_success:
        st.markdown("#### 🛡️ Data Quality & Resilience Diagnostics")
        d_c1, d_c2, d_c3, d_c4 = st.columns(4)
        with d_c1:
            st.metric("Work Order Records Cleaned", len(wo_df), f"{datasets['wo_diagnostics']['stuck_projects_count']} Stuck")
        with d_c2:
            st.metric("Deal Funnel Records Cleaned", len(deals_df), f"{datasets['deals_diagnostics']['deals_with_zero_val']} Zero-Val")
        with d_c3:
            st.metric("Cross-Board Linked Projects", datasets['linked_projects_count'], "Matched on Project Name")
        with d_c4:
            st.metric("Missing PO Dates (Work Orders)", f"{datasets['wo_diagnostics']['missing_po_date_pct']}%", "Gracefully Handled")

        st.markdown("---")
        board_view = st.radio("Select Board to Inspect", ["Work Order Tracker Data", "Deal Funnel Data"], horizontal=True)

        if board_view == "Work Order Tracker Data":
            st.markdown(f"**Work Order Tracker** ({len(wo_df)} items from Monday.com Board ID: `{WORK_ORDER_BOARD_ID}`)")
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                sector_filter = st.multiselect("Filter by Sector", sorted(wo_df["sector"].unique()), default=[])
            with f_col2:
                status_filter = st.multiselect("Filter by Execution Status", sorted(wo_df["execution_status_category"].unique()), default=[])
            with f_col3:
                owner_filter = st.multiselect("Filter by Owner", sorted(wo_df["owner"].unique()), default=[])

            filtered_wo = wo_df.copy()
            if sector_filter:
                filtered_wo = filtered_wo[filtered_wo["sector"].isin(sector_filter)]
            if status_filter:
                filtered_wo = filtered_wo[filtered_wo["execution_status_category"].isin(status_filter)]
            if owner_filter:
                filtered_wo = filtered_wo[filtered_wo["owner"].isin(owner_filter)]

            display_cols = [
                "project_name", "customer_code", "sector", "owner",
                "execution_status_category", "order_value_incl_gst",
                "billed_value_incl_gst", "collected_amount_incl_gst",
                "accounts_receivable", "software_platform"
            ]
            st.dataframe(filtered_wo[display_cols], use_container_width=True)

        else:
            st.markdown(f"**Deal Funnel Data** ({len(deals_df)} items from Monday.com Board ID: `{DEAL_FUNNEL_BOARD_ID}`)")
            df_col1, df_col2, df_col3 = st.columns(3)
            with df_col1:
                deal_sec_filter = st.multiselect("Filter by Sector", sorted(deals_df["sector"].unique()), default=[])
            with df_col2:
                deal_stat_filter = st.multiselect("Filter by Status", sorted(deals_df["deal_status_clean"].unique()), default=[])
            with df_col3:
                deal_prob_filter = st.multiselect("Filter by Probability", sorted(deals_df["closure_probability"].unique()), default=[])

            filtered_deals = deals_df.copy()
            if deal_sec_filter:
                filtered_deals = filtered_deals[filtered_deals["sector"].isin(deal_sec_filter)]
            if deal_stat_filter:
                filtered_deals = filtered_deals[filtered_deals["deal_status_clean"].isin(deal_stat_filter)]
            if deal_prob_filter:
                filtered_deals = filtered_deals[filtered_deals["closure_probability"].isin(deal_prob_filter)]

            deal_display_cols = [
                "deal_name", "client_company", "owner", "sector",
                "deal_status_clean", "pipeline_stage", "closure_probability",
                "deal_value_inr", "weighted_deal_value_inr", "product_solution_type"
            ]
            st.dataframe(filtered_deals[deal_display_cols], use_container_width=True)
