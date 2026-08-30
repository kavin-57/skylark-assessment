"""
Data Resilience and Normalization Layer
Cleans messy Monday.com boards, handles corrupted headers, standardizes data types,
calculates derived BI metrics, and generates data health diagnostics.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List, Optional

def clean_numeric_value(val: Any) -> float:
    """Safely converts string or mixed type to float, removing commas, spaces, currency symbols."""
    if val is None or pd.isna(val):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val) if not np.isnan(val) else 0.0
    
    s = str(val).strip().replace(',', '').replace('₹', '').replace('Rs.', '').replace('Rs', '').replace('HA', '').strip()
    if not s or s.lower() in ('none', 'nan', 'null', '-', ''):
        return 0.0
    
    try:
        return float(s)
    except ValueError:
        match = re.search(r'[-+]?\d*\.?\d+', s)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return 0.0
        return 0.0

def clean_date_value(val: Any) -> Optional[pd.Timestamp]:
    """Safely converts string to pandas Timestamp."""
    if val is None or pd.isna(val):
        return pd.NaT
    s = str(val).strip()
    if not s or s.lower() in ('none', 'nan', 'null', '-', ''):
        return pd.NaT
    try:
        return pd.to_datetime(s, errors='coerce')
    except Exception:
        return pd.NaT

def normalize_sector(val: Any) -> str:
    """Standardizes industry / sector naming conventions."""
    if val is None or pd.isna(val):
        return "Unspecified"
    s = str(val).strip()
    if not s or s.lower() in ('none', 'nan', 'null', '-', '', 'sector/service'):
        return "Unspecified"
    
    s_lower = s.lower()
    if "renew" in s_lower or "solar" in s_lower or "wind" in s_lower:
        return "Renewables"
    if "mining" in s_lower or "mine" in s_lower:
        return "Mining"
    if "rail" in s_lower:
        return "Railways"
    if "power" in s_lower or "transmission" in s_lower or "grid" in s_lower:
        return "Powerline"
    if "construct" in s_lower or "infra" in s_lower:
        return "Construction"
    if "dsp" in s_lower:
        return "DSP (Drone Service Provider)"
    if "tender" in s_lower:
        return "Government / Tender"
    if "security" in s_lower or "surveillance" in s_lower:
        return "Security & Surveillance"
    if "aviation" in s_lower or "airport" in s_lower:
        return "Aviation"
    if "manufactur" in s_lower:
        return "Manufacturing"
    
    return s.title()

def probability_to_rate(prob_str: Any, status: str = "") -> float:
    """Converts qualitative probability (High, Medium, Low) or status into a decimal rate."""
    if status and str(status).strip().lower() == "won":
        return 1.0
    if status and str(status).strip().lower() == "dead":
        return 0.0

    if prob_str is None or pd.isna(prob_str):
        return 0.3 # Default baseline
    
    p = str(prob_str).strip().lower()
    if "high" in p:
        return 0.8
    elif "med" in p:
        return 0.5
    elif "low" in p:
        return 0.2
    elif "won" in p:
        return 1.0
    elif "dead" in p or "lost" in p:
        return 0.0
    return 0.3

def clean_deal_funnel_df(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Cleans and standardizes Monday.com Deal Funnel DataFrame.
    Identifies mangled column headers from raw Excel imports and cleans stray header rows.
    """
    if raw_df.empty:
        return pd.DataFrame(), {"error": "Empty Deal Funnel dataframe"}

    df = raw_df.copy()

    # Exact column mapping prioritized by specific titles from the Monday board
    target_cols = {}
    assigned_targets = set()

    for col in df.columns:
        c_str = str(col).strip()
        mapped = None
        if c_str == "item_id":
            mapped = "deal_id"
        elif c_str in ("item_name", "Name", "Deal Name") and "deal_name" not in assigned_targets:
            mapped = "deal_name"
        elif "OWNER" in c_str.upper() and "owner" not in assigned_targets:
            mapped = "owner"
        elif "COMPANY" in c_str.upper() and "client_company" not in assigned_targets:
            mapped = "client_company"
        elif c_str == "On Hold" and "deal_status" not in assigned_targets:
            mapped = "deal_status"
        elif c_str == "date" and "won_date" not in assigned_targets:
            mapped = "won_date"
        elif c_str == "Medium" and "closure_probability" not in assigned_targets:
            mapped = "closure_probability"
        elif (c_str == "numeric" or "deal value" in c_str.lower()) and "deal_value_inr" not in assigned_targets:
            mapped = "deal_value_inr"
        elif c_str == "2025-06-23" and "expected_close_date" not in assigned_targets:
            mapped = "expected_close_date"
        elif c_str == "M. Projects On Hold" and "pipeline_stage" not in assigned_targets:
            mapped = "pipeline_stage"
        elif c_str == "color" and "product_solution_type" not in assigned_targets:
            mapped = "product_solution_type"
        elif c_str == "Renewables" and "sector" not in assigned_targets:
            mapped = "sector"
        elif c_str == "2024-08-09" and "lead_created_date" not in assigned_targets:
            mapped = "lead_created_date"
        else:
            mapped = c_str
        
        target_cols[col] = mapped
        assigned_targets.add(mapped)

    df = df.rename(columns=target_cols)

    # Ensure no duplicate columns
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Filter out duplicate / stray header rows (where deal_status == 'Deal Status' or sector == 'Sector/service')
    if "deal_status" in df.columns and isinstance(df["deal_status"], pd.Series):
        df = df[df["deal_status"].astype(str).str.strip().str.lower() != "deal status"]
    if "sector" in df.columns and isinstance(df["sector"], pd.Series):
        df = df[df["sector"].astype(str).str.strip().str.lower() != "sector/service"]
    if "closure_probability" in df.columns and isinstance(df["closure_probability"], pd.Series):
        df = df[df["closure_probability"].astype(str).str.strip().str.lower() != "closure probability"]

    # Fill defaults
    if "deal_name" not in df.columns:
        df["deal_name"] = "Unnamed Deal"
    df["deal_name"] = df["deal_name"].fillna("Unnamed Deal").astype(str).str.strip()

    if "owner" not in df.columns:
        df["owner"] = "Unassigned"
    df["owner"] = df["owner"].fillna("Unassigned").replace("", "Unassigned").astype(str).str.strip()

    if "client_company" not in df.columns:
        df["client_company"] = "Unspecified Client"
    df["client_company"] = df["client_company"].fillna("Unspecified Client").replace("", "Unspecified Client").astype(str).str.strip()

    if "deal_status" not in df.columns:
        df["deal_status"] = "Open"
    df["deal_status"] = df["deal_status"].fillna("Open").replace("", "Open").astype(str).str.strip()
    
    # Normalize deal status categories
    df["deal_status_clean"] = df["deal_status"].apply(
        lambda x: "Won" if "won" in str(x).lower() else ("Dead" if ("dead" in str(x).lower() or "lost" in str(x).lower()) else "Open")
    )

    if "pipeline_stage" not in df.columns:
        df["pipeline_stage"] = "Lead"
    df["pipeline_stage"] = df["pipeline_stage"].fillna("Lead").replace("", "Lead").astype(str).str.strip()

    if "sector" not in df.columns:
        df["sector"] = "Unspecified"
    df["sector"] = df["sector"].apply(normalize_sector)

    if "product_solution_type" not in df.columns:
        df["product_solution_type"] = "Pure Service"
    df["product_solution_type"] = df["product_solution_type"].fillna("Pure Service").replace("", "Pure Service").astype(str).str.strip()

    # Numeric conversion
    if "deal_value_inr" not in df.columns:
        df["deal_value_inr"] = 0.0
    df["deal_value_inr"] = df["deal_value_inr"].apply(clean_numeric_value)

    # Probability and Weighted Pipeline
    if "closure_probability" not in df.columns:
        df["closure_probability"] = "Medium"
    df["closure_probability"] = df["closure_probability"].fillna("Medium").replace("", "Medium").astype(str).str.strip()
    df["probability_rate"] = df.apply(lambda r: probability_to_rate(r.get("closure_probability"), r.get("deal_status_clean")), axis=1)
    df["weighted_deal_value_inr"] = df["deal_value_inr"] * df["probability_rate"]

    # Date parsing
    if "expected_close_date" in df.columns:
        df["expected_close_dt"] = df["expected_close_date"].apply(clean_date_value)
        df["close_year_quarter"] = df["expected_close_dt"].apply(
            lambda dt: f"{dt.year} Q{dt.quarter}" if pd.notna(dt) else "Undated"
        )
        df["close_month_year"] = df["expected_close_dt"].apply(
            lambda dt: dt.strftime("%b %Y") if pd.notna(dt) else "Undated"
        )
    else:
        df["expected_close_dt"] = pd.NaT
        df["close_year_quarter"] = "Undated"
        df["close_month_year"] = "Undated"

    if "won_date" in df.columns:
        df["won_dt"] = df["won_date"].apply(clean_date_value)
    else:
        df["won_dt"] = pd.NaT

    if "lead_created_date" in df.columns:
        df["lead_created_dt"] = df["lead_created_date"].apply(clean_date_value)
    else:
        df["lead_created_dt"] = pd.NaT

    # Data Quality Diagnostics for Deal Funnel
    total_deals = len(df)
    deals_with_zero_val = int((df["deal_value_inr"] == 0).sum())
    deals_missing_close_date = int(df["expected_close_dt"].isna().sum())
    unassigned_deals = int((df["owner"] == "Unassigned").sum())

    diagnostics = {
        "total_records": total_deals,
        "deals_with_zero_val": deals_with_zero_val,
        "deals_with_zero_val_pct": round((deals_with_zero_val / total_deals * 100), 1) if total_deals else 0,
        "deals_missing_close_date": deals_missing_close_date,
        "deals_missing_close_date_pct": round((deals_missing_close_date / total_deals * 100), 1) if total_deals else 0,
        "unassigned_deals": unassigned_deals,
        "won_count": int((df["deal_status_clean"] == "Won").sum()),
        "open_count": int((df["deal_status_clean"] == "Open").sum()),
        "dead_count": int((df["deal_status_clean"] == "Dead").sum()),
    }

    return df, diagnostics

def clean_work_orders_df(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Cleans and standardizes Monday.com Work Order Tracker DataFrame.
    """
    if raw_df.empty:
        return pd.DataFrame(), {"error": "Empty Work Orders dataframe"}

    df = raw_df.copy()

    # Column mapping dictionary
    col_mapping = {
        "item_id": "wo_id",
        "item_name": "project_name",
        "Customer Name Code": "customer_code",
        "Serial #": "serial_no",
        "Nature of Work": "contract_type",
        "Last executed month of recurring project": "last_executed_month",
        "Execution Status": "execution_status",
        "Data Delivery Date": "data_delivery_date",
        "Date of PO/LOI": "po_date",
        "Document Type": "doc_type",
        "Probable Start Date": "start_date",
        "Probable End Date": "end_date",
        "BD/KAM Personnel code": "owner",
        "Sector": "sector",
        "Type of Work": "work_type",
        "Is any Skylark software platform part of the client deliverables in this deal?": "software_platform",
        "Last invoice date": "last_invoice_date",
        "latest invoice no.": "latest_invoice_no",
        "Amount in Rupees (Excl of GST) (Masked)": "order_value_excl_gst",
        "Amount in Rupees (Incl of GST) (Masked)": "order_value_incl_gst",
        "Billed Value in Rupees (Excl of GST.) (Masked)": "billed_value_excl_gst",
        "Billed Value in Rupees (Incl of GST.) (Masked)": "billed_value_incl_gst",
        "Collected Amount in Rupees (Incl of GST.) (Masked)": "collected_amount_incl_gst",
        "Amount to be billed in Rs. (Exl. of GST) (Masked)": "unbilled_amount_excl_gst",
        "Amount to be billed in Rs. (Incl. of GST) (Masked)": "unbilled_amount_incl_gst",
        "Amount Receivable (Masked)": "accounts_receivable",
        "AR Priority account": "is_priority_ar",
        "Quantity by Ops": "quantity_ops",
        "Quantities as per PO": "quantity_po",
        "Quantity billed (till date)": "quantity_billed",
        "Balance in quantity": "quantity_balance",
        "Invoice Status": "invoice_status",
        "Expected Billing Month": "expected_billing_month",
        "Actual Billing Month": "actual_billing_month",
        "Actual Collection Month": "actual_collection_month",
        "WO Status (billed)": "wo_status",
        "Collection status": "collection_status",
        "Collection Date": "collection_date",
        "Billing Status": "billing_status"
    }

    df = df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns})
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Clean strings
    str_cols = ["project_name", "customer_code", "serial_no", "contract_type", "execution_status",
                "doc_type", "owner", "sector", "work_type", "software_platform", "billing_status", "wo_status"]
    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str).str.strip()
        else:
            df[c] = ""

    # Normalize Sector
    df["sector"] = df["sector"].apply(normalize_sector)

    # Standardize Execution Status category
    def categorize_exec_status(val: str) -> str:
        v = str(val).lower().strip()
        if "completed" in v or "executed until" in v:
            return "Completed"
        elif "ongoing" in v or "partial" in v:
            return "Ongoing"
        elif "pause" in v or "struck" in v or "stuck" in v:
            return "Stuck / Paused"
        elif "not started" in v or "pending" in v:
            return "Not Started / Pending"
        elif not v:
            return "Unspecified"
        return "Other"

    df["execution_status_category"] = df["execution_status"].apply(categorize_exec_status)

    # Clean numeric financial columns
    amount_cols = [
        "order_value_excl_gst", "order_value_incl_gst",
        "billed_value_excl_gst", "billed_value_incl_gst",
        "collected_amount_incl_gst", "unbilled_amount_excl_gst",
        "unbilled_amount_incl_gst", "accounts_receivable"
    ]
    for ac in amount_cols:
        if ac in df.columns:
            df[ac] = df[ac].apply(clean_numeric_value)
        else:
            df[ac] = 0.0

    # Ensure logical arithmetic consistency
    df["calculated_unbilled_amount"] = (df["order_value_incl_gst"] - df["billed_value_incl_gst"]).clip(lower=0.0)
    df["calculated_receivable"] = (df["billed_value_incl_gst"] - df["collected_amount_incl_gst"]).clip(lower=0.0)

    # Clean dates
    date_cols = ["po_date", "data_delivery_date", "start_date", "end_date", "last_invoice_date", "collection_date"]
    for dc in date_cols:
        if dc in df.columns:
            df[f"{dc}_dt"] = df[dc].apply(clean_date_value)
            if dc == "po_date":
                df["po_quarter"] = df[f"{dc}_dt"].apply(lambda dt: f"{dt.year} Q{dt.quarter}" if pd.notna(dt) else "Undated")
                df["po_month"] = df[f"{dc}_dt"].apply(lambda dt: dt.strftime("%b %Y") if pd.notna(dt) else "Undated")
        else:
            df[f"{dc}_dt"] = pd.NaT

    # Software platform flag
    df["has_software_platform"] = df["software_platform"].apply(
        lambda x: bool(x and str(x).strip().upper() not in ("NONE", "", "NAN", "NULL"))
    )

    # Priority flag
    df["is_priority"] = df["is_priority_ar"].apply(lambda x: "priority" in str(x).lower())

    # Data Quality Diagnostics for Work Orders
    total_wo = len(df)
    zero_val_wo = int((df["order_value_incl_gst"] == 0).sum())
    missing_po_date = int(df["po_date_dt"].isna().sum())
    stuck_wo_count = int((df["execution_status_category"] == "Stuck / Paused").sum())
    unbilled_wo_count = int((df["order_value_incl_gst"] > df["billed_value_incl_gst"]).sum())
    uncollected_wo_count = int((df["billed_value_incl_gst"] > df["collected_amount_incl_gst"]).sum())

    diagnostics = {
        "total_records": total_wo,
        "zero_val_wo": zero_val_wo,
        "missing_po_date": missing_po_date,
        "missing_po_date_pct": round((missing_po_date / total_wo * 100), 1) if total_wo else 0,
        "stuck_projects_count": stuck_wo_count,
        "unbilled_projects_count": unbilled_wo_count,
        "uncollected_projects_count": uncollected_wo_count,
        "completed_count": int((df["execution_status_category"] == "Completed").sum()),
        "ongoing_count": int((df["execution_status_category"] == "Ongoing").sum()),
        "not_started_count": int((df["execution_status_category"] == "Not Started / Pending").sum())
    }

    return df, diagnostics

def get_normalized_datasets(raw_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Takes raw Monday.com payload and produces fully cleaned, resilient DataFrames
    with cross-board links and metadata.
    """
    raw_wo = raw_data.get("work_orders", {}).get("raw_df", pd.DataFrame())
    raw_deals = raw_data.get("deal_funnel", {}).get("raw_df", pd.DataFrame())

    clean_wo_df, wo_diag = clean_work_orders_df(raw_wo)
    clean_deals_df, deals_diag = clean_deal_funnel_df(raw_deals)

    # Link datasets on project / deal name (case-insensitive strip)
    clean_wo_df["clean_join_key"] = clean_wo_df["project_name"].astype(str).str.lower().str.strip()
    clean_deals_df["clean_join_key"] = clean_deals_df["deal_name"].astype(str).str.lower().str.strip()

    linked_names = set(clean_wo_df["clean_join_key"]).intersection(set(clean_deals_df["clean_join_key"]))

    return {
        "work_orders_df": clean_wo_df,
        "deals_df": clean_deals_df,
        "wo_diagnostics": wo_diag,
        "deals_diagnostics": deals_diag,
        "linked_projects_count": len(linked_names),
        "fetched_at": raw_data.get("fetched_at", "")
    }

