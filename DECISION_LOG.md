# Decision Log: Skylark Drones Monday.com Business Intelligence Agent

**Author**: Senior Full Stack & AI Systems Engineer  
**Scope**: Monday.com Integration, Data Resilience, BI Analytics, LangChain AI Agent, Streamlit Interface  
**Date**: August 2026  

---

## 1. Key Assumptions Made

1. **Board Architecture & Schema Inference**:
   - **Deal Funnel Board (`5030968342`)**: When imported into Monday.com from raw spreadsheets, column headers were defaulted to first-row values (e.g. `OWNER_001`, `COMPANY178`, `numeric`, `2025-06-23`, `Renewables`, `color`, `M. Projects On Hold`). Furthermore, duplicated table header rows (e.g. `deal_status == 'Deal Status'`, `sector == 'Sector/service'`) existed within the dataset. We assumed programmatic column remapping and header cleaning at ingestion time is essential to prevent data corruption.
   - **Work Order Tracker (`5030968361`)**: Represents post-sales execution, field ops, and billing milestones. We assumed `Amount in Rupees (Incl of GST)` represents the true Contracted Order Value (TCV), `Billed Value (Incl of GST)` represents invoiced revenue, and `Collected Amount (Incl of GST)` represents cash realized.
   
2. **Cross-Board Linkage**:
   - The datasets share an entity relationship where opportunities in the Deal Funnel transition into Work Orders upon reaching `Stage H: Work Order Received` or `Won`.
   - Cross-referencing was established via case-insensitive, normalized project/deal names (e.g. "Sakura", "Scooby-Doo", "Appa", "Ben Tennyson"), yielding 51 matched cross-lifecycle accounts.

3. **Probability & Weighted Pipeline Valuation**:
   - Deal probabilities were modeled into deterministic weights: `Won: 100% (1.0)`, `High: 80% (0.8)`, `Medium: 50% (0.5)`, `Low: 20% (0.2)`, `Dead/Lost: 0% (0.0)`.
   - Weighted pipeline values reflect expected cash flow realization per sector and rep.

4. **Fiscal Timelines**:
   - Deals and Work Orders span FY24-25 and FY25-26. Where expected closure dates were omitted (approx. 22% of deals), they were grouped under active operational cycles with explicit caveat surfacing.

---

## 2. Trade-offs Chosen and Why

| Trade-off Decision | Alternatives Considered | Chosen Approach & Rationale |
| :--- | :--- | :--- |
| **Hybrid LangChain + Deterministic Computation** | Raw LLM Text-to-SQL / Prompt-only Math | **Tool-Calling Architecture with Deterministic Fallback**: LLMs inherently hallucinate when summing large financial floats and calculating weighted averages. We bound deterministic Python tools (Pandas) to the agent (`gpt-4o-mini`), ensuring 100% calculation accuracy. In addition, a deterministic synthesis fallback guarantees zero downtime if external API credits expire. |
| **In-Memory TTL Caching** | Persistent SQL / Postgres Mirror | **5-minute In-Memory TTL Cache with Manual Invalidation**: Given the read-only requirement and Monday.com rate limits, pulling directly via GraphQL with caching avoids stale data while eliminating database infrastructure overhead for Streamlit Community Cloud. |
| **Dynamic Schema Normalization Layer** | Hardcoded Static Column Indices | **Resilient Heuristic Column Matcher**: Hardcoded indices fail when Monday.com board owners add/reorder columns. Our resilience layer maps columns based on regex patterns, type detection, and unique identifiers. |
| **Streamlit for Executive Portal** | React + FastAPI Full Stack | **Streamlit with Custom Dark-Theme Styling**: Delivers rapid, testable, responsive executive dashboards with Plotly charts, chat streaming, and zero-config deployment on Streamlit Community Cloud within the assignment timeline. |

---

## 3. How We Interpreted "Leadership Updates"

Founders and executives do not have time to parse individual work order rows or ask 10 separate questions. "Leadership Updates" was interpreted as an **Executive Decision Cockpit & Automated Weekly Business Review (WBR) Generator**:

1. **Macro Financial & Pipeline Briefing**:
   - A single-click briefing generator summarizing: Total Open Pipeline (₹35.79 Cr), Weighted Pipeline (₹19.54 Cr), Contracted TCV (₹24.97 Cr), Billed Revenue (₹12.67 Cr), Cash Collected (₹9.04 Cr), and Outstanding Accounts Receivable (₹3.63 Cr).
2. **Actionable Risk Radar**:
   - Automatically surfaces **operational bottlenecks**: 4 stuck/paused projects with locked-up capital (₹36.29 L).
   - Flags **top overdue accounts receivable (AR)** requiring founder or BD escalation.
3. **Sectoral Performance Ranking**:
   - Identifies high-growth sectors (Mining: ₹13.75 Cr TCV; Renewables: ₹11.04 Cr TCV) and highlights software platform attach rates (Spectra & DMO).
4. **Multi-Format Exportability**:
   - Enables one-click markdown and plain-text export formatted for executive Slack channels, email updates, or board slide decks.

---

## 4. What We'd Do Differently With More Time

1. **Real-time Monday.com Webhooks**:
   - Implement bi-directional webhooks to ingest instant board mutation events (e.g. deal stage changed to won, work order marked stuck) via WebSocket streaming.
2. **Automated Executive Anomaly & Slack Alerts**:
   - Automated scheduled cron jobs alerting Slack/Teams when a project remains unbilled > 30 days after data delivery or when AR exceeds 60 days.
3. **Predictive Churn & Win Forecasting**:
   - Train a lightweight machine learning classifier (e.g., XGBoost / Logistic Regression) on historical deal parameters (BD rep, sector, deal size, product type) to predict deal win probability rather than relying solely on manual rep inputs.
4. **Fine-grained Multi-Tenant Role-Based Access Control (RBAC)**:
   - Restrict view access so BD owners see only their respective deal pipeline while founders retain unrestricted cross-board visibility.

