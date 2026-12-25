# 🚁 Skylark Drones — Monday.com Business Intelligence Agent

> **An AI-powered Business Intelligence Agent and Executive Decision Cockpit that dynamically integrates with Monday.com boards (Work Order Tracker & Deal Funnel), cleans messy real-world data, and delivers founder-level strategic insights and leadership briefings.**

---

## 🌟 Overview & Capabilities

Skylark Drones executives need fast, accurate, cross-board intelligence across deals and project execution. This agent solves data fragmentation, messy spreadsheet imports, and missing records through:

1. **Dynamic Monday.com Integration (REST/GraphQL API)**: Live, paginated synchronization with in-memory TTL caching and manual refresh triggers.
2. **Data Resilience & Normalization Engine**: Automated heuristic column remapping, stray header removal, date parsing, numeric sanitization, and data quality diagnostics.
3. **LangChain BI Agent (`gpt-4o-mini`)**: Equipped with deterministic computational tools to eliminate mathematical hallucinations on revenue, AR, and pipeline values.
4. **1-Click Executive Leadership Briefing Generator**: Automated Weekly Business Review (WBR) summaries with risk radars, sectoral rankings, and exportable reports.
5. **Executive BI Dashboard (Plotly)**: Interactive visual analytics for sales pipeline, conversion funnels, execution health, and cash flow realization.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    User([Executive / Founder]) <--> UI[Streamlit Frontend App]
    
    subgraph UI_Layer [Streamlit UI & Leadership Cockpit]
        Chat[💬 Conversational BI Chat]
        Dash[📊 Executive Dashboard & Charts]
        Brief[📋 Leadership Updates Hub]
        Explorer[🔍 Board Explorer & Quality Audit]
    end
    UI --> UI_Layer

    subgraph Agent_Layer [LangChain Intelligence Engine]
        Agent[LangChain Agent - GPT-4o-mini]
        AgentTools[Analytical Python Tools & Aggregators]
        Agent --> AgentTools
    end
    Chat <--> Agent_Layer
    Brief <--> Agent_Layer

    subgraph Data_Layer [Data Resilience & Ingestion]
        Cleaner[Data Resilience & Schema Normalizer]
        Connector[Monday.com GraphQL API Client]
        Cache[(TTL Cache & DataFrames)]
        
        Connector --> Cache
        Cache --> Cleaner
        Cleaner --> AgentTools
        Cleaner --> Dash
    end
```

---

## 🛠️ Tech Stack

- **AI & Agent Framework**: [LangChain](https://www.langchain.com/) + OpenAI (`gpt-4o-mini`)
- **Monday.com Integration**: Monday.com REST API / GraphQL API v2
- **Backend & Data Processing**: Python 3.11, [Pandas](https://pandas.pydata.org/), NumPy
- **Visualizations**: [Plotly Express](https://plotly.com/python/)
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Deployment**: Streamlit Community Cloud ready

---

## 📋 Live Monday.com Boards Configured

- **Work Order Tracker Board ID**: `5030968361` (176 records)
  - Tracks post-sales execution, field ops, delivery dates, software deliverables (Spectra/DMO), billing milestones, collections, and AR.
- **Deal Funnel Board ID**: `5030968342` (336 records)
  - Tracks sales opportunities, BD owners, client accounts, deal values, stages, win probability, and industry sectors.

---

## ⚠️ Good to know

- Without a working OpenAI key, the chat and briefings are answered by fixed rules that read the same board data. These answers are labelled, do not filter by date and cannot ask follow-up questions.
- The app has no sign-in. Anyone with the link can see the board data and use the OpenAI key, so restrict sharing and set a spending limit.

---

## 🚀 Quickstart & Local Setup

### 1. Clone or Open the Repository
```bash
git clone https://github.com/kavin-57/skylark-assessment.git
cd skylark-assessment
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Ensure your `.env` contains:
```ini
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
MONDAY_API_KEY=your_monday_api_key
MONDAY_API_URL=https://api.monday.com/v2
WORK_ORDER_BOARD_ID=5030968361
DEAL_FUNNEL_BOARD_ID=5030968342
```

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```
The application will open at `http://localhost:8501`.

---

## ☁️ Deployment to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Log in to [share.streamlit.io](https://share.streamlit.io/).
3. Click **"New app"** and select this repository, branch `main`, and main file path `app.py`.
4. In **Advanced Settings -> Secrets**, add:
```toml
OPENAI_API_KEY = "your-openai-api-key"
MONDAY_API_KEY = "your-monday-api-key"
WORK_ORDER_BOARD_ID = 5030968361
DEAL_FUNNEL_BOARD_ID = 5030968342
```
5. Click **Deploy**. The app is instantly live and accessible via a public shareable URL with zero local installation required!

---

## 📁 Repository Structure

```
├── .env.example                   # Environment template
├── .streamlit/
│   └── config.toml                # Streamlit UI theme and server configuration
├── backend/
│   ├── __init__.py                # Backend package initialization
│   ├── config.py                  # Config loader and credential management
│   ├── monday_client.py           # Monday.com GraphQL API client with cursor paging & caching
│   ├── data_resilience.py         # Resilient data cleaning & schema normalizer
│   ├── analytics_engine.py        # Deterministic financial & operational calculations
│   └── agent.py                   # LangChain agent with tool calling & leadership briefing generator
├── app.py                         # Streamlit multi-tab executive application
├── DECISION_LOG.md                # Required 2-page decision log & architectural trade-offs
├── requirements.txt               # Python package dependencies
└── README.md                      # Complete project documentation
```

---

## 📄 Key Deliverables

1. **Hosted Prototype Ready**: Configured for instant deployment on Streamlit Community Cloud.
2. **Decision Log**: See [DECISION_LOG.md](DECISION_LOG.md) for detailed assumptions, trade-offs, and leadership updates interpretation.
3. **Source Code**: Fully modularized and tested clean codebase.

