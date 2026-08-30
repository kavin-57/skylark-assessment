"""
Deterministic Analytics Engine for Skylark Drones BI Agent
Computes precise business metrics, pipeline health, cash flow, operational risks,
and structured summaries for leadership updates without hallucination.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

def format_currency_inr(val: float, compact: bool = True) -> str:
    """Formats number in Indian Rupees (INR) with Crores/Lakhs or standard formatting."""
    if val is None or np.isnan(val) or val == 0:
        return "₹0"
    
    if compact:
        abs_val = abs(val)
        sign = "-" if val < 0 else ""
        if abs_val >= 10_000_000: # 1 Crore = 10 Million
            return f"{sign}₹{abs_val / 10_000_000:.2f} Cr"
        elif abs_val >= 100_000: # 1 Lakh = 100,000
            return f"{sign}₹{abs_val / 100_000:.2f} L"
        elif abs_val >= 1_000:
            return f"{sign}₹{abs_val / 1_000:.1f}k"
        else:
            return f"{sign}₹{abs_val:,.0f}"
    
    return f"₹{val:,.2f}"

def calculate_pipeline_metrics(deals_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculates high-level metrics for Deal Funnel."""
    if deals_df.empty:
        return {}

    total_deals = len(deals_df)
    
    # Status split
    won_df = deals_df[deals_df["deal_status_clean"] == "Won"]
    open_df = deals_df[deals_df["deal_status_clean"] == "Open"]
    dead_df = deals_df[deals_df["deal_status_clean"] == "Dead"]

    total_pipeline_val = open_df["deal_value_inr"].sum()
    weighted_pipeline_val = open_df["weighted_deal_value_inr"].sum()
    won_val = won_df["deal_value_inr"].sum()
    dead_val = dead_df["deal_value_inr"].sum()

    # Win rate calculation: Won / (Won + Dead)
    resolved_count = len(won_df) + len(dead_df)
    win_rate_count_pct = round((len(won_df) / resolved_count * 100), 1) if resolved_count > 0 else 0.0
    
    resolved_val = won_val + dead_val
    win_rate_val_pct = round((won_val / resolved_val * 100), 1) if resolved_val > 0 else 0.0

    avg_deal_size = open_df["deal_value_inr"].mean() if len(open_df) > 0 else 0.0

    # Sector breakdown for Open Pipeline
    sector_summary = open_df.groupby("sector").agg(
        total_value=("deal_value_inr", "sum"),
        weighted_value=("weighted_deal_value_inr", "sum"),
        deal_count=("deal_id", "count")
    ).reset_index().sort_values(by="total_value", ascending=False)
    
    sector_summary["total_value_fmt"] = sector_summary["total_value"].apply(format_currency_inr)
    sector_summary["weighted_value_fmt"] = sector_summary["weighted_value"].apply(format_currency_inr)

    # Stage breakdown for Open Pipeline
    stage_summary = open_df.groupby("pipeline_stage").agg(
        total_value=("deal_value_inr", "sum"),
        weighted_value=("weighted_deal_value_inr", "sum"),
        deal_count=("deal_id", "count")
    ).reset_index().sort_values(by="total_value", ascending=False)
    
    stage_summary["total_value_fmt"] = stage_summary["total_value"].apply(format_currency_inr)

    # Owner breakdown
    owner_summary = deals_df.groupby("owner").agg(
        total_deals=("deal_id", "count"),
        open_deals=("deal_status_clean", lambda s: (s == "Open").sum()),
        won_deals=("deal_status_clean", lambda s: (s == "Won").sum()),
        open_pipeline_val=("deal_value_inr", lambda v: deals_df.loc[v.index][deals_df.loc[v.index]["deal_status_clean"] == "Open"]["deal_value_inr"].sum()),
        won_val=("deal_value_inr", lambda v: deals_df.loc[v.index][deals_df.loc[v.index]["deal_status_clean"] == "Won"]["deal_value_inr"].sum()),
    ).reset_index().sort_values(by="open_pipeline_val", ascending=False)
    
    owner_summary["open_pipeline_val_fmt"] = owner_summary["open_pipeline_val"].apply(format_currency_inr)
    owner_summary["won_val_fmt"] = owner_summary["won_val"].apply(format_currency_inr)

    return {
        "total_deals_count": total_deals,
        "open_deals_count": len(open_df),
        "won_deals_count": len(won_df),
        "dead_deals_count": len(dead_df),
        "total_open_pipeline_val": total_pipeline_val,
        "total_open_pipeline_val_fmt": format_currency_inr(total_pipeline_val),
        "weighted_open_pipeline_val": weighted_pipeline_val,
        "weighted_open_pipeline_val_fmt": format_currency_inr(weighted_pipeline_val),
        "won_val": won_val,
        "won_val_fmt": format_currency_inr(won_val),
        "win_rate_count_pct": win_rate_count_pct,
        "win_rate_val_pct": win_rate_val_pct,
        "avg_deal_size": avg_deal_size,
        "avg_deal_size_fmt": format_currency_inr(avg_deal_size),
        "sector_summary_df": sector_summary,
        "stage_summary_df": stage_summary,
        "owner_summary_df": owner_summary
    }

def calculate_work_order_metrics(wo_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculates operational and financial metrics for Work Orders."""
    if wo_df.empty:
        return {}

    total_wo = len(wo_df)
    
    # Financial Aggregates (Incl GST)
    total_contract_value = wo_df["order_value_incl_gst"].sum()
    total_contract_value_excl_gst = wo_df["order_value_excl_gst"].sum()
    
    total_billed = wo_df["billed_value_incl_gst"].sum()
    total_billed_excl_gst = wo_df["billed_value_excl_gst"].sum()
    
    total_collected = wo_df["collected_amount_incl_gst"].sum()
    
    # Accounts Receivable: reported + calculated
    total_ar = wo_df["accounts_receivable"].sum()
    total_unbilled = (total_contract_value - total_billed) if total_contract_value > total_billed else 0.0

    # Ratios
    collection_rate_pct = round((total_collected / total_billed * 100), 1) if total_billed > 0 else 0.0
    billing_rate_pct = round((total_billed / total_contract_value * 100), 1) if total_contract_value > 0 else 0.0

    # Execution status counts
    exec_counts = wo_df["execution_status_category"].value_counts().to_dict()
    completed_count = exec_counts.get("Completed", 0)
    ongoing_count = exec_counts.get("Ongoing", 0)
    stuck_count = exec_counts.get("Stuck / Paused", 0)
    not_started_count = exec_counts.get("Not Started / Pending", 0)

    # Stuck Projects details
    stuck_df = wo_df[wo_df["execution_status_category"] == "Stuck / Paused"]
    stuck_contract_value = stuck_df["order_value_incl_gst"].sum()
    stuck_unbilled_value = stuck_df["unbilled_amount_incl_gst"].sum()

    # Sector Breakdown for Work Orders
    wo_sector_summary = wo_df.groupby("sector").agg(
        project_count=("wo_id", "count"),
        total_order_val=("order_value_incl_gst", "sum"),
        total_billed=("billed_value_incl_gst", "sum"),
        total_collected=("collected_amount_incl_gst", "sum"),
        total_ar=("accounts_receivable", "sum"),
        unbilled_backlog=("unbilled_amount_incl_gst", "sum")
    ).reset_index().sort_values(by="total_order_val", ascending=False)

    wo_sector_summary["total_order_val_fmt"] = wo_sector_summary["total_order_val"].apply(format_currency_inr)
    wo_sector_summary["total_billed_fmt"] = wo_sector_summary["total_billed"].apply(format_currency_inr)
    wo_sector_summary["total_collected_fmt"] = wo_sector_summary["total_collected"].apply(format_currency_inr)
    wo_sector_summary["total_ar_fmt"] = wo_sector_summary["total_ar"].apply(format_currency_inr)

    # Top AR Outstanding Clients
    top_ar_df = wo_df[wo_df["accounts_receivable"] > 0].sort_values(by="accounts_receivable", ascending=False).head(10)[
        ["project_name", "customer_code", "sector", "owner", "accounts_receivable", "billed_value_incl_gst", "collected_amount_incl_gst", "is_priority_ar"]
    ]

    return {
        "total_work_orders": total_wo,
        "total_contract_value": total_contract_value,
        "total_contract_value_fmt": format_currency_inr(total_contract_value),
        "total_contract_value_excl_gst": total_contract_value_excl_gst,
        "total_contract_value_excl_gst_fmt": format_currency_inr(total_contract_value_excl_gst),
        "total_billed": total_billed,
        "total_billed_fmt": format_currency_inr(total_billed),
        "total_collected": total_collected,
        "total_collected_fmt": format_currency_inr(total_collected),
        "total_ar": total_ar,
        "total_ar_fmt": format_currency_inr(total_ar),
        "total_unbilled": total_unbilled,
        "total_unbilled_fmt": format_currency_inr(total_unbilled),
        "collection_rate_pct": collection_rate_pct,
        "billing_rate_pct": billing_rate_pct,
        "completed_count": completed_count,
        "ongoing_count": ongoing_count,
        "stuck_count": stuck_count,
        "not_started_count": not_started_count,
        "stuck_contract_value": stuck_contract_value,
        "stuck_contract_value_fmt": format_currency_inr(stuck_contract_value),
        "stuck_unbilled_value": stuck_unbilled_value,
        "stuck_unbilled_value_fmt": format_currency_inr(stuck_unbilled_value),
        "wo_sector_summary_df": wo_sector_summary,
        "top_ar_df": top_ar_df
    }

def get_cross_board_synthesis(deals_df: pd.DataFrame, wo_df: pd.DataFrame) -> Dict[str, Any]:
    """Correlates Deal Funnel with Work Order execution to produce full lifecycle funnel."""
    pipeline_m = calculate_pipeline_metrics(deals_df)
    wo_m = calculate_work_order_metrics(wo_df)

    # Combined Sector Matrix
    deal_sectors = pipeline_m.get("sector_summary_df", pd.DataFrame())
    wo_sectors = wo_m.get("wo_sector_summary_df", pd.DataFrame())

    if not deal_sectors.empty and not wo_sectors.empty:
        merged_sectors = pd.merge(
            deal_sectors[["sector", "total_value", "weighted_value", "deal_count"]],
            wo_sectors[["sector", "total_order_val", "total_billed", "total_collected", "total_ar", "project_count"]],
            on="sector",
            how="outer"
        ).fillna(0.0)
    elif not wo_sectors.empty:
        merged_sectors = wo_sectors.copy()
    else:
        merged_sectors = deal_sectors.copy()

    return {
        "pipeline_metrics": pipeline_m,
        "work_order_metrics": wo_m,
        "cross_sector_matrix": merged_sectors,
        "funnel_stages": [
            {"stage": "Open Pipeline", "amount": pipeline_m.get("total_open_pipeline_val", 0), "fmt": pipeline_m.get("total_open_pipeline_val_fmt", "₹0")},
            {"stage": "Weighted Pipeline", "amount": pipeline_m.get("weighted_open_pipeline_val", 0), "fmt": pipeline_m.get("weighted_open_pipeline_val_fmt", "₹0")},
            {"stage": "Deals Won (Historical)", "amount": pipeline_m.get("won_val", 0), "fmt": pipeline_m.get("won_val_fmt", "₹0")},
            {"stage": "Work Orders Executed", "amount": wo_m.get("total_contract_value", 0), "fmt": wo_m.get("total_contract_value_fmt", "₹0")},
            {"stage": "Billed Invoices", "amount": wo_m.get("total_billed", 0), "fmt": wo_m.get("total_billed_fmt", "₹0")},
            {"stage": "Collected Cash", "amount": wo_m.get("total_collected", 0), "fmt": wo_m.get("total_collected_fmt", "₹0")},
            {"stage": "Pending AR", "amount": wo_m.get("total_ar", 0), "fmt": wo_m.get("total_ar_fmt", "₹0")}
        ]
    }

