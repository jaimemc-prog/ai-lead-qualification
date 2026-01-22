import os
import re
import json
import uuid
import time
from typing import Optional, Literal, Dict, Any, List

from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, EmailStr, Field, ValidationError, conint
import httpx
from bs4 import BeautifulSoup

# =========================
# Load .env (robusto)
# =========================
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

APP = FastAPI(title="Lead Enrichment Service", version="1.0.0")

HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "20"))
USER_AGENT = os.getenv("USER_AGENT", "LeadQualifierBot/1.0")

# =========================
# Gemini config (ONLY)
# =========================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not loaded. Check python-service/.env")


# =========================
# Schemas
# =========================
class LeadIn(BaseModel):
    lead_id: Optional[str] = None
    run_id: str
    email: EmailStr
    full_name: str
    company_name: str
    website: Optional[str] = None
    country: str
    lead_source: Literal["Website", "Referral", "LinkedIn", "Event", "Other"]
    budget_range: Literal["<$1k", "$1–5k", "$5–15k", "$15k+"]
    notes: Optional[str] = None
    consent: bool = True


class AIResult(BaseModel):
    company_summary: str = Field(..., min_length=10)
    fit_assessment: str = Field(..., min_length=10)
    lead_score: conint(ge=0, le=100)
    recommended_action: Literal[
        "send_email", "book_demo", "request_more_info", "discard"
    ]


class EnrichOut(BaseModel):
    lead_id: str
    run_id: str
    company_website_final: Optional[str]
    company_info_json: Dict[str, Any]
    ai_summary: str
    ai_fit_assessment: str
    ai_score: int
    ai_recommended_action: str
    debug: Dict[str, Any]


# =========================
# Helpers
# =========================
def normalize_website(url: str) -> str:
    url = url.strip()
    if not url:
        return url
    if not re.match(r"^https?://", url, flags=re.I):
        url = "https://" + url
    return url


def guess_website_from_company(company: str) -> List[str]:
    base = re.sub(r"[^a-zA-Z0-9]", "", company.lower())
    if not base:
        return []
    return [
        f"https://{base}.com",
        f"https://www.{base}.com",
        f"https://{base}.io",
        f"https://www.{base}.io",
        f"https://{base}.mx",
        f"https://www.{base}.mx",
    ]


async def fetch_url_text(url: str) -> Dict[str, Any]:
    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(
        timeout=HTTP_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers=headers,
    ) as client:
        r = await client.get(url)
        r.raise_for_status()

    soup = BeautifulSoup(r.text, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    text = " ".join(soup.get_text(" ").split())

    # Limita tamaño para que no explote el prompt
    text = text[:4000]

    return {"url": url, "title": title, "text": text}


async def discover_company_website(lead: LeadIn) -> Optional[str]:
    candidates = []
    if lead.website:
        candidates.append(normalize_website(lead.website))
    candidates.extend(guess_website_from_company(lead.company_name))

    for url in candidates:
        try:
            info = await fetch_url_text(url)
            if info.get("text"):
                return info["url"]
        except Exception:
            continue
    return None


# =========================
# Gemini JSON helpers
# =========================
def extract_json_block(text: str) -> str:
    """
    Quita fences tipo ```json ... ``` y devuelve el contenido.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    return text.strip()


def safe_json_loads(text: str) -> Dict[str, Any]:
    text = extract_json_block(text)
    if not text.endswith("}"):
        raise ValueError("JSON appears truncated (missing closing brace).")
    return json.loads(text)


# =========================
# Gemini LLM
# =========================
def build_prompt(company_payload: Dict[str, Any], lead: LeadIn) -> str:
    # contexto corto para reducir tokens
    abc_context = (
        "ABC Company sells AI customer-support automation for small/mid e-commerce businesses."
    )

    return f"""
You are an AI lead qualification assistant.

BUSINESS CONTEXT:
{abc_context}

LEAD:
Company: {lead.company_name}
Country: {lead.country}
Source: {lead.lead_source}
Budget: {lead.budget_range}
Notes: {lead.notes or ""}

PUBLIC INFO:
Title: {company_payload.get("title","")}
URL: {company_payload.get("url","")}
Text: {company_payload.get("text","")}

Return ONLY valid JSON with EXACT keys:
{{
  "company_summary": "string",
  "fit_assessment": "string",
  "lead_score": number (0-100),
  "recommended_action": "send_email" | "book_demo" | "request_more_info" | "discard"
}}

Rules:
- 80–100: strong e-commerce + clear support automation need + budget >= $5–15k
- 50–79: plausible fit but unclear
- 0–49: poor fit or budget too low
No markdown. JSON only. Must end with '}}'.
""".strip()


async def call_gemini_json(prompt: str) -> Dict[str, Any]:
    model = GEMINI_MODEL.strip()
    if not model.startswith("models/"):
        model = "models/" + model

    url = f"https://generativelanguage.googleapis.com/v1/{model}:generateContent"
    params = {"key": GEMINI_API_KEY}

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2000,
        },
    }

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        r = await client.post(url, params=params, json=payload)
        if r.status_code >= 400:
            # no exponemos URL con key
            raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:800]}")
        data = r.json()

    try:
        cand = data["candidates"][0]
        finish_reason = cand.get("finishReason", "")
        text = cand["content"]["parts"][0]["text"]

        if finish_reason == "MAX_TOKENS":
            raise ValueError("Gemini hit MAX_TOKENS (likely truncated JSON).")

        return safe_json_loads(text)
    except Exception:
        raise RuntimeError(f"Unexpected Gemini response: {data}")


async def call_llm_validated(prompt: str) -> AIResult:
    last_err = None
    for _ in range(2):
        try:
            raw = await call_gemini_json(prompt)
            return AIResult.model_validate(raw)
        except (json.JSONDecodeError, ValidationError, KeyError, ValueError, RuntimeError) as e:
            last_err = e
            prompt = (
                "IMPORTANT: Output MUST be complete JSON and MUST end with '}'. "
                "No markdown. No extra text.\n\n" + prompt
            )
    raise RuntimeError(f"LLM response invalid or failed: {last_err}")


# =========================
# Debug: List Models
# =========================
@APP.get("/debug/list-models")
async def list_models():
    url = "https://generativelanguage.googleapis.com/v1/models"
    params = {"key": GEMINI_API_KEY}
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        r = await client.get(url, params=params)
        body = r.json() if "application/json" in r.headers.get("content-type", "") else r.text
        return {"status_code": r.status_code, "body": body}


# =========================
# Endpoint
# =========================
@APP.post("/enrich-lead", response_model=EnrichOut)
async def enrich_lead(lead: LeadIn):
    start = time.time()

    if not lead.lead_id:
        lead.lead_id = str(uuid.uuid4())

    # regla dura de consentimiento
    if lead.consent is False:
        return EnrichOut(
            lead_id=lead.lead_id,
            run_id=lead.run_id,
            company_website_final=None,
            company_info_json={},
            ai_summary="No consent provided.",
            ai_fit_assessment="Discard due to missing consent.",
            ai_score=0,
            ai_recommended_action="discard",
            debug={
                "elapsed_seconds": round(time.time() - start, 2),
                "llm": "gemini",
                "model": GEMINI_MODEL,
            },
        )

    website_final = await discover_company_website(lead)

    company_info = {"url": None, "title": "", "text": ""}
    if website_final:
        try:
            company_info = await fetch_url_text(website_final)
        except Exception as e:
            company_info = {
                "url": website_final,
                "title": "",
                "text": "",
                "fetch_error": str(e),
            }

    prompt = build_prompt(company_info, lead)

    try:
        ai = await call_llm_validated(prompt)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM failed: {e}")

    elapsed = round(time.time() - start, 2)

    return EnrichOut(
        lead_id=lead.lead_id,
        run_id=lead.run_id,
        company_website_final=website_final,
        company_info_json=company_info,
        ai_summary=ai.company_summary,
        ai_fit_assessment=ai.fit_assessment,
        ai_score=int(ai.lead_score),
        ai_recommended_action=ai.recommended_action,
        debug={
            "elapsed_seconds": elapsed,
            "llm": "gemini",
            "model": GEMINI_MODEL,
        },
    )
