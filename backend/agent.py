"""
LangChain Business Intelligence Agent for Skylark Drones
Integrates with Monday.com datasets via deterministic analytical tools,
providing founder-level insights, clarifying questions, leadership briefings,
and a resilient fallback engine when OpenAI quota is exhausted.
"""

import json
import re
import pandas as pd
from typing import Dict, Any, List, Optional
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from backend.config import OPENAI_API_KEY, OPENAI_MODEL
from backend.monday_client import get_live_boards_data
from backend.data_resilience import get_normalized_datasets
from backend.analytics_engine import (
    calculate_pipeline_metrics,
    calculate_work_order_metrics,
    get_cross_board_synthesis,
    format_currency_inr
)

# Global dataset accessor for tools
def _get_active_datasets():
    raw_data = get_live_boards_data()
    return get_normalized_datasets(raw_data)

@tool
def get_financial_kpis() -> str:
    """Returns top-level financial metrics from Work Order Tracker: Total Contract Value, Billed, Collected, AR, and Collection Efficiency."""
    data = _get_active_datasets()
    wo_m = calculate_work_order_metrics(data["work_orders_df"])
    res = {
        "total_contract_value_incl_gst": wo_m.get("total_contract_value_fmt"),
        "total_contract_value_excl_gst": wo_m.get("total_contract_value_excl_gst_fmt"),
        "total_billed_incl_gst": wo_m.get("total_billed_fmt"),
        "total_collected_cash": wo_m.get("total_collected_fmt"),
        "total_accounts_receivable_ar": wo_m.get("total_ar_fmt"),
        "total_unbilled_backlog": wo_m.get("total_unbilled_fmt"),
        "collection_rate_pct": f"{wo_m.get('collection_rate_pct')}%",
        "billing_realization_rate_pct": f"{wo_m.get('billing_rate_pct')}%",
        "total_work_orders_count": wo_m.get("total_work_orders")
    }
    return json.dumps(res, indent=2)

@tool
def get_pipeline_kpis() -> str:
    """Returns top-level pipeline health metrics from Deal Funnel: Total Open Pipeline, Weighted Pipeline, Won Value, Win Rate, and Total Deals."""
    data = _get_active_datasets()
    pipe_m = calculate_pipeline_metrics(data["deals_df"])
    res = {
        "total_open_pipeline_val": pipe_m.get("total_open_pipeline_val_fmt"),
        "weighted_open_pipeline_val": pipe_m.get("weighted_open_pipeline_val_fmt"),
        "historical_won_val": pipe_m.get("won_val_fmt"),
        "win_rate_count_pct": f"{pipe_m.get('win_rate_count_pct')}%",
        "win_rate_value_pct": f"{pipe_m.get('win_rate_val_pct')}%",
        "avg_deal_size": pipe_m.get("avg_deal_size_fmt"),
        "open_deals_count": pipe_m.get("open_deals_count"),
        "won_deals_count": pipe_m.get("won_deals_count"),
        "dead_deals_count": pipe_m.get("dead_deals_count"),
        "total_deals_count": pipe_m.get("total_deals_count")
    }
    return json.dumps(res, indent=2)

@tool
def query_pipeline_data(
    sector: Optional[str] = None,
    owner: Optional[str] = None,
    status: Optional[str] = None,
    probability: Optional[str] = None,
    limit: int = 10
) -> str:
    """Queries and filters Deal Funnel data by sector, BD owner, deal status (Won, Open, Dead), or probability (High, Medium, Low)."""
    data = _get_active_datasets()
    df = data["deals_df"].copy()
    
    if sector and sector.lower() != "all":
        df = df[df["sector"].astype(str).str.lower().str.contains(sector.lower())]
    if owner and owner.lower() != "all":
        df = df[df["owner"].astype(str).str.lower().str.contains(owner.lower())]
    if status and status.lower() != "all":
        df = df[df["deal_status_clean"].astype(str).str.lower() == status.lower()]
    if probability and probability.lower() != "all":
        df = df[df["closure_probability"].astype(str).str.lower().str.contains(probability.lower())]

    total_filtered_val = df["deal_value_inr"].sum()
    weighted_filtered_val = df["weighted_deal_value_inr"].sum()

    records = []
    for _, r in df.head(limit).iterrows():
        records.append({
            "deal_name": r.get("deal_name"),
            "client": r.get("client_company"),
            "owner": r.get("owner"),
            "sector": r.get("sector"),
            "status": r.get("deal_status_clean"),
            "stage": r.get("pipeline_stage"),
            "probability": r.get("closure_probability"),
            "deal_value": format_currency_inr(r.get("deal_value_inr", 0)),
            "weighted_value": format_currency_inr(r.get("weighted_deal_value_inr", 0)),
            "expected_close": str(r.get("expected_close_date", "")),
            "product_type": r.get("product_solution_type")
        })

    summary = {
        "matching_records_count": len(df),
        "total_deal_value": format_currency_inr(total_filtered_val),
        "weighted_deal_value": format_currency_inr(weighted_filtered_val),
        "sample_records": records
    }
    return json.dumps(summary, indent=2)

@tool
def query_work_orders(
    sector: Optional[str] = None,
    owner: Optional[str] = None,
    execution_status: Optional[str] = None,
    billing_status: Optional[str] = None,
    has_software: Optional[bool] = None,
    limit: int = 10
) -> str:
    """Queries and filters Work Order Tracker data by sector, BD/KAM owner, execution status (Completed, Ongoing, Stuck / Paused, Not Started), or billing status."""
    data = _get_active_datasets()
    df = data["work_orders_df"].copy()

    if sector and sector.lower() != "all":
        df = df[df["sector"].astype(str).str.lower().str.contains(sector.lower())]
    if owner and owner.lower() != "all":
        df = df[df["owner"].astype(str).str.lower().str.contains(owner.lower())]
    if execution_status and execution_status.lower() != "all":
        df = df[df["execution_status_category"].astype(str).str.lower().str.contains(execution_status.lower())]
    if billing_status and billing_status.lower() != "all":
        df = df[df["billing_status"].astype(str).str.lower().str.contains(billing_status.lower())]
    if has_software is not None:
        df = df[df["has_software_platform"] == has_software]

    total_order_val = df["order_value_incl_gst"].sum()
    total_billed_val = df["billed_value_incl_gst"].sum()
    total_collected_val = df["collected_amount_incl_gst"].sum()
    total_ar_val = df["accounts_receivable"].sum()

    records = []
    for _, r in df.head(limit).iterrows():
        records.append({
            "project_name": r.get("project_name"),
            "customer_code": r.get("customer_code"),
            "serial_no": r.get("serial_no"),
            "sector": r.get("sector"),
            "owner": r.get("owner"),
            "execution_status": r.get("execution_status"),
            "execution_category": r.get("execution_status_category"),
            "contract_type": r.get("contract_type"),
            "order_value": format_currency_inr(r.get("order_value_incl_gst", 0)),
            "billed_value": format_currency_inr(r.get("billed_value_incl_gst", 0)),
            "collected_amount": format_currency_inr(r.get("collected_amount_incl_gst", 0)),
            "accounts_receivable": format_currency_inr(r.get("accounts_receivable", 0)),
            "unbilled_amount": format_currency_inr(r.get("unbilled_amount_incl_gst", 0)),
            "software_platform": r.get("software_platform")
        })

    summary = {
        "matching_records_count": len(df),
        "total_order_value": format_currency_inr(total_order_val),
        "total_billed_value": format_currency_inr(total_billed_val),
        "total_collected_value": format_currency_inr(total_collected_val),
        "total_accounts_receivable": format_currency_inr(total_ar_val),
        "sample_records": records
    }
    return json.dumps(summary, indent=2)

@tool
def get_sector_deep_dive(sector_name: Optional[str] = None) -> str:
    """Returns sector-level comparison across both Deal Funnel and Work Orders, including revenue, pipeline, and execution status."""
    data = _get_active_datasets()
    synthesis = get_cross_board_synthesis(data["deals_df"], data["work_orders_df"])
    matrix_df = synthesis["cross_sector_matrix"]

    if sector_name and sector_name.lower() != "all":
        matrix_df = matrix_df[matrix_df["sector"].astype(str).str.lower().str.contains(sector_name.lower())]

    records = []
    for _, r in matrix_df.iterrows():
        records.append({
            "sector": r.get("sector"),
            "open_pipeline_value": format_currency_inr(r.get("total_value", 0)),
            "weighted_pipeline_value": format_currency_inr(r.get("weighted_value", 0)),
            "open_deals_count": int(r.get("deal_count", 0)),
            "contracted_work_orders_val": format_currency_inr(r.get("total_order_val", 0)),
            "billed_revenue": format_currency_inr(r.get("total_billed", 0)),
            "collected_cash": format_currency_inr(r.get("total_collected", 0)),
            "accounts_receivable": format_currency_inr(r.get("total_ar", 0)),
            "work_orders_count": int(r.get("project_count", 0))
        })

    return json.dumps(records, indent=2)

@tool
def get_stuck_projects_and_risks() -> str:
    """Identifies operational bottlenecks: projects stuck in execution, high unbilled backlog, and top overdue AR accounts."""
    data = _get_active_datasets()
    wo_df = data["work_orders_df"]
    
    stuck_df = wo_df[wo_df["execution_status_category"] == "Stuck / Paused"]
    high_ar_df = wo_df[wo_df["accounts_receivable"] > 100_000].sort_values(by="accounts_receivable", ascending=False).head(5)

    stuck_projects = []
    for _, r in stuck_df.iterrows():
        stuck_projects.append({
            "project_name": r.get("project_name"),
            "customer_code": r.get("customer_code"),
            "sector": r.get("sector"),
            "owner": r.get("owner"),
            "order_value": format_currency_inr(r.get("order_value_incl_gst", 0)),
            "unbilled_amount": format_currency_inr(r.get("unbilled_amount_incl_gst", 0)),
            "status_details": r.get("execution_status")
        })

    top_ar_risk = []
    for _, r in high_ar_df.iterrows():
        top_ar_risk.append({
            "project_name": r.get("project_name"),
            "customer_code": r.get("customer_code"),
            "owner": r.get("owner"),
            "sector": r.get("sector"),
            "ar_outstanding": format_currency_inr(r.get("accounts_receivable", 0)),
            "billed_value": format_currency_inr(r.get("billed_value_incl_gst", 0)),
            "collected_amount": format_currency_inr(r.get("collected_amount_incl_gst", 0)),
            "is_priority": bool(r.get("is_priority"))
        })

    return json.dumps({
        "stuck_projects_count": len(stuck_projects),
        "stuck_projects": stuck_projects,
        "top_ar_risks": top_ar_risk
    }, indent=2)

@tool
def get_owner_performance() -> str:
    """Returns BD/KAM owner performance breakdown: deals won, active pipeline, and revenue collected."""
    data = _get_active_datasets()
    pipe_m = calculate_pipeline_metrics(data["deals_df"])
    owner_df = pipe_m.get("owner_summary_df", pd.DataFrame())

    records = []
    for _, r in owner_df.iterrows():
        records.append({
            "owner": r.get("owner"),
            "total_deals": int(r.get("total_deals", 0)),
            "won_deals": int(r.get("won_deals", 0)),
            "open_deals": int(r.get("open_deals", 0)),
            "open_pipeline_val": r.get("open_pipeline_val_fmt"),
            "won_val": r.get("won_val_fmt")
        })

    return json.dumps(records, indent=2)

@tool
def get_data_quality_report() -> str:
    """Returns data quality diagnostics, null percentages, and data caveats for both Monday.com boards."""
    data = _get_active_datasets()
    return json.dumps({
        "deal_funnel_diagnostics": data["deals_diagnostics"],
        "work_order_diagnostics": data["wo_diagnostics"],
        "linked_projects_count": data["linked_projects_count"],
        "last_sync": data["fetched_at"]
    }, indent=2)

AVAILABLE_TOOLS = [
    get_financial_kpis,
    get_pipeline_kpis,
    query_pipeline_data,
    query_work_orders,
    get_sector_deep_dive,
    get_stuck_projects_and_risks,
    get_owner_performance,
    get_data_quality_report
]

SYSTEM_PROMPT = """
You are the Executive Business Intelligence AI Agent for Skylark Drones.
Your role is to assist founders, C-level executives, and business unit leaders with quick, highly accurate, and strategically contextualized business insights derived dynamically from Monday.com boards (Work Order Tracker & Deal Funnel).

Business Context for Skylark Drones:
1. Business Offerings:
   - Drone Survey & Inspection Services (Topography, Volumetric, Powerline Inspection, Mining, Infrastructure, Hydrology).
   - Proprietary Software Platforms: Spectra (cloud drone data management & photogrammetry) and DMO (Drone Mission Operations).
   - Enterprise Hardware & Drone Delivery Solutions.
2. Key Client Verticals / Sectors:
   - Mining, Renewables (Solar/Wind), Railways, Powerline, Construction / Infrastructure, DSP (Drone Service Providers), Government / Tenders.
3. Key Financial Metrics:
   - Pipeline Value: Open opportunities in Deal Funnel, weighted by probability (High 80%, Medium 50%, Low 20%).
   - Contracted Order Value (TCV): Total order amount in Work Order Tracker (Incl/Excl GST).
   - Billing Realization & Cash Collection: Billed amount vs collected amount.
   - Accounts Receivable (AR): Outstanding cash pending collection.
   - Backlog: Unbilled amounts on ongoing contracts.

Behavior & Guidelines:
- Always use the provided tools to fetch precise mathematical data before responding. Never guess or hallucinate financial numbers.
- Provide founder-level synthesis: Start with high-impact key takeaways, followed by concise structured tables, actionable strategic insights, and relevant operational caveats or data quality warnings.
- If a query is ambiguous (e.g., "How are we doing this quarter?"), interpret reasonable defaults (current FY active data) or ask a concise clarifying question if critical parameters are missing.
- When reporting financial figures, format them clearly in Indian Rupees (e.g. ₹2.50 Cr, ₹45.2 L).
- Always highlight operational risks (e.g. stuck projects, high unbilled backlog, overdue AR) when relevant.
"""

SECTOR_WORDS = {
    "renewables": ["Renewables"], "renewable": ["Renewables"], "solar": ["Renewables"], "wind": ["Renewables"],
    "mining": ["Mining"], "railways": ["Railways"], "railway": ["Railways"], "rail": ["Railways"],
    "powerline": ["Powerline"], "construction": ["Construction"], "dsp": ["DSP (Drone Service Provider)"],
    "energy": ["Renewables", "Powerline"],
}


def _words(text: str) -> set:
    """Whole words only, so that "ar" does not match "are" or "year"."""
    return set(re.findall(r"[a-z]+", text.lower()))


def _load_metrics():
    data = _get_active_datasets()
    return (data,
            calculate_pipeline_metrics(data["deals_df"]),
            calculate_work_order_metrics(data["work_orders_df"]))


def _sector_section(sector: str) -> str:
    data, _, _ = _load_metrics()
    deals = data["deals_df"][data["deals_df"]["sector"] == sector]
    work = data["work_orders_df"][data["work_orders_df"]["sector"] == sector]
    open_deals = deals[deals["deal_status_clean"] == "Open"]
    tcv = work["order_value_incl_gst"].sum()
    billed = work["billed_value_incl_gst"].sum()
    collected = work["collected_amount_incl_gst"].sum()
    status = work["execution_status_category"].value_counts()
    status_text = ", ".join(f"{count} {name.lower()}" for name, count in status.items()) or "none"
    money = format_currency_inr
    return f"""### {sector}

| Metric | Value |
| :--- | :--- |
| Open pipeline | {money(open_deals["deal_value_inr"].sum())} ({len(open_deals)} deals) |
| Weighted pipeline | {money(open_deals["weighted_deal_value_inr"].sum())} |
| Deals won | {money(deals[deals["deal_status_clean"] == "Won"]["deal_value_inr"].sum())} |
| Contracted work orders | {money(tcv)} ({len(work)} orders) |
| Billed | {money(billed)} ({round(billed / tcv * 100, 1) if tcv else 0}% of contracted) |
| Collected | {money(collected)} ({round(collected / billed * 100, 1) if billed else 0}% of billed) |
| Accounts receivable | {money(work["accounts_receivable"].sum())} |

Work order status: {status_text}.
"""


def _pipeline_section() -> str:
    data, pipe, _ = _load_metrics()
    rows = "".join(
        f"| {r['sector']} | {r['total_value_fmt']} | {r['weighted_value_fmt']} | {r['deal_count']} |\n"
        for _, r in pipe["sector_summary_df"].head(8).iterrows())
    missing = data["deals_diagnostics"]["deals_missing_close_date"]
    return f"""### Sales pipeline

- Open pipeline: **{pipe['total_open_pipeline_val_fmt']}** across {pipe['open_deals_count']} deals
- Weighted by probability: **{pipe['weighted_open_pipeline_val_fmt']}**
- Deals won: {pipe['won_val_fmt']} (win rate {pipe['win_rate_count_pct']}% by count)

| Sector | Open value | Weighted | Deals |
| :--- | :--- | :--- | :--- |
{rows}
{missing} deal records have no expected close date.
"""


def _finance_section() -> str:
    _, _, wo = _load_metrics()
    rows = "".join(
        f"| {r['customer_code']} ({r['project_name']}) | {r['sector']} | {r['owner']} | "
        f"{format_currency_inr(r['accounts_receivable'])} |\n"
        for _, r in wo["top_ar_df"].head(5).iterrows())
    return f"""### Revenue and cash

| Metric | Value |
| :--- | :--- |
| Contracted (incl. GST) | {wo['total_contract_value_fmt']} ({wo['total_work_orders']} work orders) |
| Contracted (excl. GST) | {wo['total_contract_value_excl_gst_fmt']} |
| Billed | {wo['total_billed_fmt']} ({wo['billing_rate_pct']}% of contracted) |
| Collected | {wo['total_collected_fmt']} ({wo['collection_rate_pct']}% of billed) |
| Accounts receivable | {wo['total_ar_fmt']} |
| Not yet billed | {wo['total_unbilled_fmt']} |

#### Largest receivables

| Customer / project | Sector | Owner | Outstanding |
| :--- | :--- | :--- | :--- |
{rows}"""


def _operations_section() -> str:
    data, _, wo = _load_metrics()
    work = data["work_orders_df"]
    rows = "".join(
        f"| {r['project_name']} | {r['customer_code']} | {r['sector']} | {r['owner']} | "
        f"{format_currency_inr(r['order_value_incl_gst'])} | {r['execution_status']} |\n"
        for _, r in work[work["execution_status_category"] == "Stuck / Paused"].iterrows())
    table = f"""
| Project | Customer | Sector | Owner | Value | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
{rows}""" if rows else "No work orders are marked stuck or paused."
    return f"""### Delivery and risks

- Completed: {wo['completed_count']} | Ongoing: {wo['ongoing_count']} | Not started: {wo['not_started_count']}
- Stuck or paused: **{wo['stuck_count']}**, worth {wo['stuck_contract_value_fmt']}

{table}
"""


def _owner_section() -> str:
    _, pipe, _ = _load_metrics()
    rows = "".join(
        f"| {r['owner']} | {r['total_deals']} | {r['won_deals']} | {r['open_deals']} | "
        f"{r['open_pipeline_val_fmt']} | {r['won_val_fmt']} |\n"
        for _, r in pipe["owner_summary_df"].head(8).iterrows())
    return f"""### Owner performance

| Owner | Deals | Won | Open | Open value | Won value |
| :--- | :--- | :--- | :--- | :--- | :--- |
{rows}"""


def fallback_deterministic_synthesizer(user_query: str) -> str:
    """Answer from the board data with fixed rules when the AI model is unavailable."""
    words = _words(user_query)
    sectors = []
    for word, names in SECTOR_WORDS.items():
        if word in words:
            sectors += [n for n in names if n not in sectors]

    if sectors:
        answer = "\n".join(_sector_section(s) for s in sectors)
    elif words & {"stuck", "paused", "risk", "risks", "bottleneck", "bottlenecks", "execution", "operational"}:
        answer = _operations_section()
    elif words & {"owner", "owners", "bd", "kam", "rep", "reps", "team"}:
        answer = _owner_section()
    elif words & {"revenue", "financial", "billed", "billing", "collected", "collection", "cash",
                  "receivable", "receivables", "ar", "gst"}:
        answer = _finance_section()
    elif words & {"pipeline", "deal", "deals", "sector", "sectors"}:
        answer = _pipeline_section()
    else:
        answer = "\n".join([_pipeline_section(), _finance_section()])

    if words & {"quarter", "month", "week", "year"}:
        answer += "\n*These figures cover all dates on the boards; date filtering needs the AI model.*\n"
    return answer


def fallback_briefing(briefing_type: str) -> str:
    kind = _words(briefing_type)
    if "financial" in kind:
        sections = [_finance_section()]
    elif "pipeline" in kind:
        sections = [_pipeline_section(), _owner_section()]
    elif "operational" in kind:
        sections = [_operations_section()]
    else:
        sections = [_finance_section(), _pipeline_section(), _operations_section(), _owner_section()]
    return f"## {briefing_type}\n\n" + "\n".join(sections)

def run_agent_query(
    user_query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    openai_api_key: Optional[str] = None,
    openai_model: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes a user query using the LangChain agent with tool calling loop.
    Gracefully falls back to deterministic synthesizer if API credits are exhausted or key fails.
    """
    key = openai_api_key or OPENAI_API_KEY
    model_name = openai_model or OPENAI_MODEL

    try:
        if not key:
            raise ValueError("No OpenAI API key")
        llm = ChatOpenAI(
            model=model_name,
            api_key=key,
            temperature=0.0
        )
        llm_with_tools = llm.bind_tools(AVAILABLE_TOOLS)

        tool_map = {t.name: t for t in AVAILABLE_TOOLS}
        messages = [SystemMessage(content=SYSTEM_PROMPT)]

        if chat_history:
            for msg in chat_history[-6:]:
                role = msg.get("role")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        messages.append(HumanMessage(content=user_query))

        tools_called = []
        max_steps = 6
        step = 0

        while step < max_steps:
            step += 1
            response = llm_with_tools.invoke(messages)
            messages.append(response)

            if not response.tool_calls:
                return {
                    "answer": response.content,
                    "tools_used": tools_called,
                    "engine": "langchain_openai",
                    "status": "success"
                }

            for tc in response.tool_calls:
                tool_name = tc["name"]
                tool_args = tc.get("args", {})
                tools_called.append({"tool": tool_name, "args": tool_args})

                tool_func = tool_map.get(tool_name)
                if tool_func:
                    try:
                        tool_output = tool_func.invoke(tool_args)
                    except Exception as e:
                        tool_output = json.dumps({"error": f"Tool execution failed: {str(e)}"})
                else:
                    tool_output = json.dumps({"error": f"Unknown tool: {tool_name}"})

                messages.append(ToolMessage(content=tool_output, tool_call_id=tc["id"]))

        final_response = llm.invoke(messages)
        return {
            "answer": final_response.content,
            "tools_used": tools_called,
            "engine": "langchain_openai",
            "status": "success"
        }

    except Exception as e:
        # Fallback to deterministic executive synthesizer
        fallback_answer = ("> Answered by built-in rules, not the AI model.\n\n"
                           + fallback_deterministic_synthesizer(user_query))
        return {
            "answer": fallback_answer,
            "tools_used": [{"tool": "deterministic_analytics_engine", "args": {"reason": f"AI model unavailable ({type(e).__name__})"}}],
            "engine": "deterministic_fallback",
            "notice": f"OpenAI API status ({type(e).__name__}): Operating in high-precision Deterministic BI Engine mode.",
            "status": "success"
        }

def generate_leadership_briefing(
    briefing_type: str = "comprehensive",
    openai_api_key: Optional[str] = None
) -> str:
    """
    Generates a structured, executive-ready Leadership Briefing / Weekly Business Review (WBR)
    based on live Monday.com metrics.
    """
    prompt = f"""
    Generate an Executive Leadership Briefing for Skylark Drones Founders and Executive Committee.
    Focus mode: {briefing_type.upper()}.

    Include the following structured sections:
    1. Executive Summary & Top 3 Headlines (Macro view of revenue, pipeline health, cash flow)
    2. Revenue & Cash Collection Health (Contracted TCV, Billed Invoices, Collected Cash, Outstanding AR)
    3. Pipeline Health & Sectoral Deep-Dive (Top pipeline drivers, weighted value, key sectors: Mining, Renewables, Railways, Powerline)
    4. Operational Execution & Risk Radar (Completed vs Ongoing projects, Stalled/Paused work orders, High-exposure clients)
    5. Commercial Performance (Top performing BD/KAM owners, conversion rates)
    6. Recommended Strategic Actions for the Week (Founder-level actionable priorities)
    """

    res = run_agent_query(prompt, openai_api_key=openai_api_key)
    if res["engine"] == "deterministic_fallback":
        return "> Built from board data by fixed rules, not the AI model.\n\n" + fallback_briefing(briefing_type)
    return res["answer"]

