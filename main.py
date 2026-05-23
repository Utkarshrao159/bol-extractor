from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from src.agent import run_extraction
import os

app = FastAPI(title="BoL Extractor — LangGraph Agent")

app.mount("/static", StaticFiles(directory="static"), name="static")


class ExtractRequest(BaseModel):
    text: str


@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.post("/extract")
def extract(req: ExtractRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(req.text) > 8000:
        raise HTTPException(status_code=400, detail="Text too long (max 8000 chars).")
    result = run_extraction(req.text)
    return {
        "status": result["status"],
        "fields": result.get("validated") or result.get("extracted"),
        "issues": result.get("issues", []),
        "anomalies": result.get("anomalies", []),
        "hold_flag": result.get("hold_flag"),
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/sample")
def sample():
    return {
        "text": """BILL OF LADING

B/L Number: COSU6182743910
Date of Issue: 15 March 2024
Place of Issue: Shanghai, China

SHIPPER:
Shenzhen Electronics Co. Ltd.
Building 7, Longhua District
Shenzhen, Guangdong 518109, China
Tel: +86-755-8888-0000

CONSIGNEE:
Acme Imports Pvt. Ltd.
42 Nehru Place, New Delhi
Delhi 110019, India

NOTIFY PARTY:
Same as Consignee

Vessel: COSCO FORTUNE        Voyage No: 024E
Port of Loading: SHANGHAI, CHINA
Port of Discharge: NHAVA SHEVA (JNPT), INDIA

Container No: COSU6182743-9    Seal No: IND884321
No. of Packages: 240 CARTONS
Description: ELECTRONIC COMPONENTS - LED MODULES
Gross Weight: 4,820 KGS
Measurement: 18.5 CBM

FREIGHT TERMS: FREIGHT PREPAID
"""
    }
