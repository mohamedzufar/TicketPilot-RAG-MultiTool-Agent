# TicketPilot — Unified AI Support Operations Agent (Weeks 1–3)

A single Streamlit application combining the Week 1 order lookup tool-calling demo, Week 2 multi-tool support triage, and Week 3 policy-grounded retrieval-augmented generation (RAG).

## Included capabilities

### Week 1 — Order intelligence and function calling
- Groq-powered tool calling for order status lookup.
- Mock order records and unknown-order handling.

### Week 2 — Multi-tool triage
- Ticket classification: billing, shipping, bug, other.
- Mock refund eligibility assessment.
- Multi-turn tool orchestration with a five-round safety cap.
- Tool execution trace and human-review fallback.

### Week 3 — Policy-grounded RAG
- Six editable `.txt` policy documents in `knowledge_base/`.
- Word-based chunking with a 240-word target.
- Local TF-IDF vector representations and cosine-similarity retrieval.
- SHA-256 content hashes and JSON vector cache at `cache/policy_vectors.json`.
- `search_policy_docs(query, top_k=3)` exposed as a callable agent tool.
- Policy source filenames included in generated replies; missing rules require an explicit cannot-confirm response.

**Technical note:** Groq is used for LLM inference and tool calling. The Groq key is the only API key required. Retrieval vectors are local TF-IDF representations, not neural sentence embeddings; this avoids a second external embedding API and makes the demo reproducible offline after dependencies are installed. Cache entries are keyed by chunk hash. On the first retrieval, the fitted vocabulary, IDF weights, and sparse document vectors are written to JSON. Subsequent retrievals restore that index and reuse unchanged vectors without refitting.

## Setup — Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Set your own Groq key in `.env`:

```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never commit `.env` or share screenshots containing the key. The `.env` file is ignored by Git. For Streamlit Cloud, add `GROQ_API_KEY` and `GROQ_MODEL` in App Settings → Secrets using TOML:

```toml
GROQ_API_KEY = "your_actual_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-20b"
```

## Run the application

```powershell
streamlit run app.py
```

Or run `run.bat` on Windows. CLI batch mode:

```powershell
python run_cli.py
```

## Run tests (no Groq API call required)

```powershell
python -m pytest -q
```

If a globally installed pytest plugin causes startup errors on Windows, use:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -m pytest -q
```

## Week 3 acceptance checks

1. Refund ticket T002 should call policy retrieval and cite `refund_policy.txt`.
2. Shipping ticket T006 should call policy retrieval and cite `shipping_policy.txt`.
3. Return ticket T010 should retrieve `returns_policy.txt`.
4. T012 asks for a compensation rule not present in the knowledge base; the agent must say it cannot confirm instead of inventing a number.
5. Run retrieval twice and inspect `cache/policy_vectors.json` / Knowledge Base & Cache. Chunk hashes identify unchanged content.

The LLM chooses tools based on the system prompt. Always inspect the execution trace for the required retrieval call; model behavior can vary by model version.

## Architecture

```text
Streamlit UI
   └── TicketPilot agent (one Groq API configuration)
       ├── Week 1: lookup_order_status
       ├── Week 2: classify_ticket_category
       ├── Week 2: check_refund_eligibility
       └── Week 3: search_policy_docs
             ├── knowledge_base/*.txt
             ├── chunk_text()
             ├── TF-IDF vectors
             ├── cosine similarity
             └── hash-keyed JSON cache
```

## Important limitations

- Orders, refunds, and tickets are fictional mock data; no real store, courier, payment, or refund system is connected.
- Refund eligibility is a demonstration rule and never issues a refund.
- This is an internship learning project, not a production customer-support deployment. Production use would require authentication, authorization, real data integrations, observability, privacy controls, evaluation, and a persistent retrieval index.
