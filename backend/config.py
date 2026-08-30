import os
from dotenv import load_dotenv

load_dotenv()

# Streamlit secrets support if available
def get_secret(key: str, default: str = "") -> str:
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)

# API Keys & Defaults loaded securely from .env or environment
OPENAI_API_KEY = get_secret("OPENAI_API_KEY", "")
OPENAI_MODEL = get_secret("OPENAI_MODEL", "gpt-4o-mini")

MONDAY_API_KEY = get_secret("MONDAY_API_KEY", "")
MONDAY_API_URL = get_secret("MONDAY_API_URL", "https://api.monday.com/v2")

# Board IDs
WORK_ORDER_BOARD_ID = int(get_secret("WORK_ORDER_BOARD_ID", "5030968361"))
DEAL_FUNNEL_BOARD_ID = int(get_secret("DEAL_FUNNEL_BOARD_ID", "5030968342"))

# Cache TTL in seconds
DATA_CACHE_TTL_SECONDS = int(get_secret("DATA_CACHE_TTL_SECONDS", "300"))
