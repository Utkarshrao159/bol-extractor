# BoL Field Extractor — LangGraph Agent

A multi-node LangGraph agent that extracts structured fields from Bill of Lading documents using Claude as the LLM backbone.

## What it does

Paste raw Bill of Lading text → a two-node LangGraph pipeline runs:

1. **Extract node** — LLM parses 17 structured fields (shipper, consignee, ports, container number, etc.)
2. **Validate node** — checks critical fields, computes completeness score, flags missing data
3. **Structured output** — clean JSON + visual UI with completeness indicator

## Why this matters

Bills of Lading are the core document in global freight. Manually extracting fields from them is a major pain point for logistics teams. This agent automates that extraction with governed, validated output — exactly the kind of problem agentic AI is built for.

## Tech stack

- **LangGraph** — agent orchestration (StateGraph, conditional edges, typed state)
- **Gemini 1.5 Flash** — LLM for field extraction (via Google AI free tier)
- **FastAPI** — REST backend with streaming-ready architecture
- **Vanilla JS + HTML** — lightweight frontend, no framework overhead

## LangGraph architecture

```
[START]
   │
   ▼
[extract_node]  ←── LLM extracts 17 fields from raw text
   │
   ▼ (conditional edge: success → validate, error → END)
[validate_node] ←── checks critical fields, computes completeness
   │
   ▼
[END]
```

State schema:
```python
class BolState(TypedDict):
    raw_text: str
    extracted: Optional[dict]
    validated: Optional[dict]
    issues: list[str]
    status: str   # extracting | validating | done | error
```

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/bol-extractor
cd bol-extractor
pip install -r requirements.txt
cp .env.example .env   # add your GOOGLE_API_KEY
uvicorn main:app --reload
# open http://localhost:8000
```

## Deploy on Render

1. Push to GitHub
2. New Web Service → connect repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add env var: `GOOGLE_API_KEY`

## Fields extracted

| Field | Description |
|---|---|
| B/L Number | Unique document identifier |
| Shipper | Exporter details |
| Consignee | Importer details |
| Notify Party | Third-party notification |
| Port of Loading | Origin port |
| Port of Discharge | Destination port |
| Vessel & Voyage | Ship name and voyage number |
| Container No. | Container identifier |
| Seal No. | Security seal |
| Goods Description | Cargo description |
| Gross Weight | Total weight |
| Measurement | Volume in CBM |
| No. of Packages | Package count |
| Freight Terms | Prepaid/Collect |
| Date & Place of Issue | Document metadata |
