"""
Monday.com GraphQL API Client
Dynamically fetches boards, handles pagination, cursor traversal, and rate limiting with caching.
"""

import time
import requests
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from backend.config import MONDAY_API_KEY, MONDAY_API_URL, WORK_ORDER_BOARD_ID, DEAL_FUNNEL_BOARD_ID, DATA_CACHE_TTL_SECONDS

# In-memory cache
_CACHE = {
    "data": None,
    "timestamp": 0,
    "work_order_board_id": None,
    "deal_funnel_board_id": None,
    "api_key": None
}

class MondayAPIError(Exception):
    """Custom exception for Monday.com API interactions."""
    pass

def fetch_raw_board_data(board_id: int, api_key: Optional[str] = None) -> Tuple[str, Dict[str, str], List[Dict[str, Any]]]:
    """
    Fetches raw items and columns from a Monday.com board using GraphQL API v2.
    Handles cursor pagination seamlessly.
    """
    key = api_key or MONDAY_API_KEY
    if not key:
        raise MondayAPIError("Monday.com API key is missing. Please provide a valid API key.")

    headers = {
        "Authorization": key,
        "Content-Type": "application/json",
        "API-Version": "2024-01"
    }

    # Initial query
    query_first = f"""
    {{
      boards(ids: [{board_id}]) {{
        id
        name
        columns {{
          id
          title
          type
        }}
        items_page(limit: 500) {{
          cursor
          items {{
            id
            name
            column_values {{
              id
              type
              text
              value
            }}
          }}
        }}
      }}
    }}
    """

    try:
        resp = requests.post(MONDAY_API_URL, json={"query": query_first}, headers=headers, timeout=30)
    except requests.exceptions.RequestException as e:
        raise MondayAPIError(f"Network error while connecting to Monday.com: {str(e)}")

    if resp.status_code != 200:
        raise MondayAPIError(f"Monday.com API returned HTTP {resp.status_code}: {resp.text}")

    data = resp.json()
    if "errors" in data and data["errors"]:
        error_msg = "; ".join([e.get("message", "Unknown error") for e in data["errors"]])
        raise MondayAPIError(f"Monday.com GraphQL error: {error_msg}")

    boards = data.get("data", {}).get("boards", [])
    if not boards:
        raise MondayAPIError(f"No board found with ID: {board_id}. Check your permissions or Board ID.")

    board = boards[0]
    board_name = board.get("name", f"Board {board_id}")
    columns = {col["id"]: col["title"] for col in board.get("columns", [])}
    
    items_page = board.get("items_page", {})
    items = list(items_page.get("items", []))
    cursor = items_page.get("cursor")

    # Follow pagination cursors
    while cursor:
        query_next = f"""
        {{
          next_items_page(limit: 500, cursor: "{cursor}") {{
            cursor
            items {{
              id
              name
              column_values {{
                id
                type
                text
                value
              }}
            }}
          }}
        }}
        """
        # A failed page must not pass as complete data.
        try:
            resp_next = requests.post(MONDAY_API_URL, json={"query": query_next}, headers=headers, timeout=30)
            resp_next.raise_for_status()
            data_next = resp_next.json()
        except (requests.exceptions.RequestException, ValueError) as e:
            raise MondayAPIError(f"Could not fetch the next page from Monday.com: {e}")
        if data_next.get("errors"):
            raise MondayAPIError(f"Monday.com GraphQL error: {data_next['errors'][0].get('message')}")
        next_page = data_next["data"]["next_items_page"]
        items.extend(next_page.get("items", []))
        cursor = next_page.get("cursor")

    return board_name, columns, items

def convert_items_to_df(columns_dict: Dict[str, str], items: List[Dict[str, Any]]) -> pd.DataFrame:
    """Converts Monday.com raw item list to a flat Pandas DataFrame."""
    rows = []
    for item in items:
        row = {
            "item_id": item.get("id"),
            "item_name": item.get("name")
        }
        for cv in item.get("column_values", []):
            col_id = cv.get("id")
            col_title = columns_dict.get(col_id, col_id)
            row[col_title] = cv.get("text")
        rows.append(row)
    return pd.DataFrame(rows)

def get_live_boards_data(
    api_key: Optional[str] = None,
    work_order_board_id: Optional[int] = None,
    deal_funnel_board_id: Optional[int] = None,
    force_refresh: bool = False
) -> Dict[str, Any]:
    """
    Fetches both Work Order and Deal Funnel boards with caching.
    Returns dictionary with raw dataframes, metadata, and fetch status.
    """
    global _CACHE

    current_time = time.time()
    wo_id = work_order_board_id or WORK_ORDER_BOARD_ID
    deal_id = deal_funnel_board_id or DEAL_FUNNEL_BOARD_ID
    key = api_key or MONDAY_API_KEY

    # Check cache validity
    if (
        not force_refresh
        and _CACHE["data"] is not None
        and (current_time - _CACHE["timestamp"]) < DATA_CACHE_TTL_SECONDS
        and _CACHE["work_order_board_id"] == wo_id
        and _CACHE["deal_funnel_board_id"] == deal_id
        and _CACHE["api_key"] == key
    ):
        return _CACHE["data"]

    # Fetch Work Orders
    wo_name, wo_cols, wo_items = fetch_raw_board_data(wo_id, key)
    wo_raw_df = convert_items_to_df(wo_cols, wo_items)

    # Fetch Deal Funnel
    deal_name, deal_cols, deal_items = fetch_raw_board_data(deal_id, key)
    deal_raw_df = convert_items_to_df(deal_cols, deal_items)

    result = {
        "work_orders": {
            "board_id": wo_id,
            "board_name": wo_name,
            "columns": wo_cols,
            "raw_df": wo_raw_df,
            "item_count": len(wo_raw_df)
        },
        "deal_funnel": {
            "board_id": deal_id,
            "board_name": deal_name,
            "columns": deal_cols,
            "raw_df": deal_raw_df,
            "item_count": len(deal_raw_df)
        },
        "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(current_time)),
        "status": "success"
    }

    # Update cache
    _CACHE = {
        "data": result,
        "timestamp": current_time,
        "work_order_board_id": wo_id,
        "deal_funnel_board_id": deal_id,
        "api_key": key
    }

    return result

def clear_cache():
    """Manually invalidates board data cache."""
    global _CACHE
    _CACHE = {
        "data": None,
        "timestamp": 0,
        "work_order_board_id": None,
        "deal_funnel_board_id": None,
        "api_key": None
    }

