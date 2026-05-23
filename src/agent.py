from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import json
import re
import os
from datetime import datetime, date
from dotenv import load_dotenv

load_dotenv()


FIELD_NAMES = [
    "shipper_name", "consignee_name", "notify_party",
    "port_of_loading", "port_of_discharge", "vessel_name",
    "voyage_number", "bill_of_lading_number", "container_number",
    "seal_number", "description_of_goods", "gross_weight",
    "measurement", "number_of_packages", "freight_terms",
    "date_of_issue", "place_of_issue",
]

CRITICAL_FIELDS = [
    "shipper_name", "consignee_name", "port_of_loading",
    "port_of_discharge", "bill_of_lading_number",
]


# ── State ─────────────────────────────────────────────────────────────────────
class BolState(TypedDict):
    raw_text: str
    extracted: Optional[dict]
    validated: Optional[dict]
    issues: list[str]
    anomalies: list[dict]
    hold_flag: Optional[str]
    status: str  # "extracting" | "validating" | "anomaly_check" | "done" | "error"


# ── LLM ───────────────────────────────────────────────────────────────────────
def get_llm():
    return ChatGroq(model="llama-3.1-8b-instant")


def _get_value(field_data):
    """Extract the string value from a confidence-wrapped field or plain string."""
    if isinstance(field_data, dict):
        return field_data.get("value")
    return field_data


# ── Node 1: Extract ───────────────────────────────────────────────────────────
def extract_node(state: BolState) -> BolState:
    system = SystemMessage(content="""You are a logistics document parser.
Extract the following 17 fields from the Bill of Lading text.
Return EACH field as an object with exactly three keys:
  "value"          – the extracted string, or null if not found
  "confidence"     – "high" (exact match in text), "medium" (inferred/abbreviated), or "low" (uncertain)
  "source_snippet" – the exact phrase from the document that was used (≤ 60 chars), or null if not found

Respond ONLY with a valid JSON object — no markdown fences, no explanation.

{
  "shipper_name":          {"value": null, "confidence": "low", "source_snippet": null},
  "consignee_name":        {"value": null, "confidence": "low", "source_snippet": null},
  "notify_party":          {"value": null, "confidence": "low", "source_snippet": null},
  "port_of_loading":       {"value": null, "confidence": "low", "source_snippet": null},
  "port_of_discharge":     {"value": null, "confidence": "low", "source_snippet": null},
  "vessel_name":           {"value": null, "confidence": "low", "source_snippet": null},
  "voyage_number":         {"value": null, "confidence": "low", "source_snippet": null},
  "bill_of_lading_number": {"value": null, "confidence": "low", "source_snippet": null},
  "container_number":      {"value": null, "confidence": "low", "source_snippet": null},
  "seal_number":           {"value": null, "confidence": "low", "source_snippet": null},
  "description_of_goods":  {"value": null, "confidence": "low", "source_snippet": null},
  "gross_weight":          {"value": null, "confidence": "low", "source_snippet": null},
  "measurement":           {"value": null, "confidence": "low", "source_snippet": null},
  "number_of_packages":    {"value": null, "confidence": "low", "source_snippet": null},
  "freight_terms":         {"value": null, "confidence": "low", "source_snippet": null},
  "date_of_issue":         {"value": null, "confidence": "low", "source_snippet": null},
  "place_of_issue":        {"value": null, "confidence": "low", "source_snippet": null}
}""")

    human = HumanMessage(content=f"Bill of Lading text:\n\n{state['raw_text']}")

    try:
        response = get_llm().invoke([system, human])
        raw = response.content.strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
        extracted = json.loads(raw)
        return {**state, "extracted": extracted, "status": "validating"}
    except Exception as e:
        return {**state, "status": "error", "issues": [f"Extraction failed: {str(e)}"]}


# ── Node 2: Validate ──────────────────────────────────────────────────────────
def validate_node(state: BolState) -> BolState:
    data = dict(state["extracted"] or {})
    issues = []

    for field in CRITICAL_FIELDS:
        if not _get_value(data.get(field)):
            issues.append(f"Missing critical field: {field.replace('_', ' ').title()}")

    filled = sum(1 for f in FIELD_NAMES if _get_value(data.get(f)))
    data["_validation"] = {
        "issues": issues,
        "is_complete": len(issues) == 0,
        "completeness_pct": round((filled / len(FIELD_NAMES)) * 100),
    }

    return {**state, "validated": data, "issues": issues, "status": "anomaly_check"}


# ── Node 3: Anomaly detection ─────────────────────────────────────────────────
def anomaly_node(state: BolState) -> BolState:
    data = state.get("validated") or state.get("extracted") or {}
    anomalies = []

    def get_val(field):
        return _get_value(data.get(field))

    # (a) gross weight vs package count ratio
    gw_str = get_val("gross_weight")
    np_str = get_val("number_of_packages")
    if gw_str and np_str:
        gw_match = re.search(r'[\d.]+', gw_str.replace(',', ''))
        np_match = re.search(r'\d+', np_str.replace(',', ''))
        if gw_match and np_match:
            try:
                gw = float(gw_match.group())
                np_ = int(np_match.group())
                if np_ > 0:
                    ratio = gw / np_
                    if ratio > 5000 or ratio < 0.05:
                        anomalies.append({
                            "type": "weight_ratio",
                            "message": f"Unusual weight-to-package ratio: {ratio:.1f} kg/package",
                            "severity": "warning",
                        })
            except (ValueError, ZeroDivisionError):
                pass

    # (b) port of loading equals port of discharge
    pol = get_val("port_of_loading")
    pod = get_val("port_of_discharge")
    if pol and pod and pol.strip().upper() == pod.strip().upper():
        anomalies.append({
            "type": "same_ports",
            "message": f"Port of Loading equals Port of Discharge: {pol}",
            "severity": "critical",
        })

    # (c) date of issue is in the future
    date_str = get_val("date_of_issue")
    if date_str:
        for fmt in ["%d %B %Y", "%B %d, %Y", "%d/%m/%Y", "%m/%d/%Y",
                    "%Y-%m-%d", "%d-%m-%Y", "%d %b %Y", "%b %d, %Y"]:
            try:
                parsed_date = datetime.strptime(date_str.strip(), fmt).date()
                if parsed_date > date.today():
                    anomalies.append({
                        "type": "future_date",
                        "message": f"Date of Issue is in the future: {date_str}",
                        "severity": "critical",
                    })
                break
            except ValueError:
                continue

    # (d) ISO 6346 container number: 4 uppercase letters + 7 digits
    container_str = get_val("container_number")
    if container_str:
        clean = re.sub(r'[\s\-]', '', container_str.upper())
        if not re.match(r'^[A-Z]{4}\d{7}$', clean):
            anomalies.append({
                "type": "container_format",
                "message": f"Container '{container_str}' doesn't match ISO 6346 (4 letters + 7 digits)",
                "severity": "warning",
            })

    return {**state, "anomalies": anomalies, "status": "done"}


# ── Node 4: Alert (critical anomalies only) ───────────────────────────────────
def alert_node(state: BolState) -> BolState:
    return {**state, "hold_flag": "HOLD — manual review required", "status": "done"}


# ── Routers ───────────────────────────────────────────────────────────────────
def route_after_extract(state: BolState) -> str:
    return "validate" if state["status"] == "validating" else END


def route_after_anomaly(state: BolState) -> str:
    has_critical = any(a.get("severity") == "critical" for a in state.get("anomalies", []))
    return "alert" if has_critical else END


# ── Build Graph ───────────────────────────────────────────────────────────────
def build_graph():
    graph = StateGraph(BolState)
    graph.add_node("extract", extract_node)
    graph.add_node("validate", validate_node)
    graph.add_node("anomaly", anomaly_node)
    graph.add_node("alert", alert_node)

    graph.set_entry_point("extract")
    graph.add_conditional_edges("extract", route_after_extract, {
        "validate": "validate",
        END: END,
    })
    graph.add_edge("validate", "anomaly")
    graph.add_conditional_edges("anomaly", route_after_anomaly, {
        "alert": "alert",
        END: END,
    })
    graph.add_edge("alert", END)
    return graph.compile()


bol_graph = build_graph()


def run_extraction(text: str) -> dict:
    initial_state: BolState = {
        "raw_text": text,
        "extracted": None,
        "validated": None,
        "issues": [],
        "anomalies": [],
        "hold_flag": None,
        "status": "extracting",
    }
    return bol_graph.invoke(initial_state)
