"""
AI Trading Bot — FastAPI / Python Quantitative & AI Engine Bridge
Run locally on your whitelisted static IP machine (223.235.241.210):
    pip install -r fastapi_backend/requirements.txt
    uvicorn fastapi_backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import csv
import io
import math
import os
import re
import time
import uuid
from urllib.request import Request, urlopen
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlencode, urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from fastapi_backend.ai_engine import (
    evaluate_iron_condor_python_ai,
    evaluate_strategy_python_ai,
    is_python_ai_configured,
)
from fastapi_backend.quant_engine import compute_iron_condor_snapshot, compute_macd_stochastics_scan_row
from fastapi_backend.volume_profile_engine import calculate_volume_profile_row, calculate_volume_profile_diagnostics

load_dotenv()

try:
    from fyers_apiv3 import fyersModel
except ImportError:
    fyersModel = None  # Install fyers-apiv3 for live brokerage calls

app = FastAPI(title="AI Trading Bot FastAPI Python Engine", version="2.0.0")

ALLOWED_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,"
        "https://ais-dev-uhdl4ebocadlhnfvmwohvo-229004384314.asia-east1.run.app,"
        "https://ais-pre-uhdl4ebocadlhnfvmwohvo-229004384314.asia-east1.run.app",
    ).split(",")
    if origin.strip()
]
# APP_URL is the deployed frontend origin (not the Cloudflare API tunnel URL).
frontend_origin = (os.getenv("APP_URL") or "").strip().rstrip("/")
if frontend_origin and frontend_origin not in ALLOWED_ORIGINS:
    ALLOWED_ORIGINS.append(frontend_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# In-memory session state (never written to disk)
SESSION_STATE: Dict[str, Any] = {
    "access_token": os.getenv("FYERS_ACCESS_TOKEN"),
    "app_id": os.getenv("FYERS_APP_ID"),
    "client_name": None,
    "fyers": None,
}

STATIC_IP = "223.235.241.210"
APP_NAME = "Algo trading app"


class FyersAuthPayload(BaseModel):
    app_id: Optional[str] = None
    secret_id: Optional[str] = None
    return_url: Optional[str] = None
    auth_code: Optional[str] = None
    state: Optional[str] = ""
    redirect_url: Optional[str] = None


class DecipherUrlPayload(BaseModel):
    redirect_url: str


def decipher_fyers_url(raw_url: str) -> Dict[str, Any]:
    """Automatically extract auth_code, state, s, and code from any Fyers redirect URL."""
    trimmed = raw_url.strip()
    if not trimmed:
        return {"valid": False, "auth_code": "", "state": "", "s": "", "code": "", "error": "Empty URL."}

    if trimmed.startswith("http://") or trimmed.startswith("https://"):
        query = urlparse(trimmed).query
    elif trimmed.startswith("?"):
        query = trimmed[1:]
    elif "auth_code=" in trimmed or "code_token=" in trimmed:
        query = trimmed
    else:
        return {
            "valid": False,
            "auth_code": "",
            "state": "",
            "s": "",
            "code": "",
            "error": "URL must start with http(s):// or contain auth_code=.",
        }

    params = parse_qs(query, keep_blank_values=True)
    auth_code = (params.get("auth_code") or params.get("code_token") or [""])[0]
    state = (params.get("state") or [""])[0]
    status = (params.get("s") or [""])[0]
    code = (params.get("code") or [""])[0]

    if not auth_code:
        return {
            "valid": False,
            "auth_code": "",
            "state": state,
            "s": status,
            "code": code,
            "error": "No auth_code parameter found in the pasted URL.",
        }

    return {
        "valid": True,
        "auth_code": auth_code,
        "state": state,
        "s": status or "ok",
        "code": code or "200",
    }


class OrderPayload(BaseModel):
    symbol: str
    exchange: str = "NFO"
    side: str = Field(..., pattern="^(BUY|SELL)$")
    orderType: str = "LIMIT"
    product: str = "MARGIN"
    qty: int = Field(..., gt=0)
    price: Optional[float] = 0.0
    triggerPrice: Optional[float] = 0.0
    tag: Optional[str] = APP_NAME


class BasketPayload(BaseModel):
    orders: List[OrderPayload]
    app_name: Optional[str] = APP_NAME
    static_ip: Optional[str] = STATIC_IP


class EvaluatePayload(BaseModel):
    symbol: str
    strategy: str = "Iron Condor"
    tradingDate: Optional[str] = ""
    expiryDate: Optional[str] = ""
    spotPrice: Optional[float] = 0.0
    iv: Optional[float] = 0.0
    hv10: Optional[float] = 0.0
    hv30: Optional[float] = 0.0
    adx14: Optional[float] = 0.0
    rsiDaily: Optional[float] = 0.0
    rsiWeekly: Optional[float] = 0.0
    indiaVix: Optional[float] = 0.0
    niftyTrend: Optional[str] = ""


class IronCondorAiPayload(BaseModel):
    snapshot: Dict[str, Any]


# FYERS NSE equity-derivatives Symbol Master cache.
_FO_MASTER_CACHE: Dict[str, Dict[str, int]] = {}
_FO_MASTER_LOADED_AT: Dict[str, float] = {}
_FO_MASTER_TTL_SECONDS = 12 * 60 * 60


def _load_fyers_fo_symbol_master(exchange_segment: str) -> Dict[str, int]:
    """Return exact FYERS option ticker -> exchange minimum lot size mapping."""
    segment = exchange_segment.upper()
    if segment not in {"NSE", "BSE"}:
        raise HTTPException(status_code=422, detail=f"Unsupported derivatives exchange: {segment}")
    now = time.monotonic()
    cached = _FO_MASTER_CACHE.get(segment, {})
    if cached and now - _FO_MASTER_LOADED_AT.get(segment, 0.0) < _FO_MASTER_TTL_SECONDS:
        return cached

    url = f"https://public.fyers.in/sym_details/{segment}_FO.csv"
    request = Request(url, headers={"User-Agent": "RemoteWalker/1.0"})
    try:
        with urlopen(request, timeout=20) as response:
            csv_text = response.read().decode("utf-8-sig")
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to download FYERS exchange Symbol Master; refusing to guess lot size: {exc}",
        ) from exc

    mapping: Dict[str, int] = {}
    for row in csv.reader(io.StringIO(csv_text)):
        # FYERS CSV columns: 0 Fytoken, 1 Symbol Details, 2 Instrument type,
        # 3 Minimum lot size, ... 9 Symbol ticker, ... 16 Option type.
        if len(row) <= 16:
            continue
        ticker = row[9].strip()
        option_type = row[16].strip().upper()
        try:
            minimum_lot_size = int(float(row[3]))
        except (TypeError, ValueError):
            continue
        if ticker and option_type in {"CE", "PE"} and minimum_lot_size > 0:
            mapping[ticker] = minimum_lot_size

    if not mapping:
        raise HTTPException(
            status_code=503,
            detail="FYERS NSE_FO Symbol Master contained no valid option lot sizes; refusing to use a fallback.",
        )

    _FO_MASTER_CACHE[segment] = mapping
    _FO_MASTER_LOADED_AT[segment] = now
    return mapping


def _resolve_fyers_option_lot_size(option_chain_raw: List[Dict[str, Any]], underlying: str) -> int:
    """Resolve lot size by matching live option-chain tickers to FYERS Symbol Master."""
    masters: Dict[str, Dict[str, int]] = {}
    matched_sizes = set()
    for contract in option_chain_raw:
        if str(contract.get("option_type", "")).upper() not in {"CE", "PE"}:
            continue
        ticker = str(contract.get("symbol", "")).strip()
        segment = ticker.split(":", 1)[0].upper() if ":" in ticker else "NSE"
        if segment not in masters:
            masters[segment] = _load_fyers_fo_symbol_master(segment)
        lot_size = masters[segment].get(ticker)
        if lot_size:
            matched_sizes.add(lot_size)

    if not matched_sizes:
        raise HTTPException(
            status_code=422,
            detail=f"Could not match any {underlying} option-chain contract to the FYERS NSE_FO Symbol Master. Lot size was not guessed.",
        )
    if len(matched_sizes) != 1:
        raise HTTPException(
            status_code=422,
            detail=f"FYERS Symbol Master returned inconsistent lot sizes for {underlying}: {sorted(matched_sizes)}.",
        )
    return matched_sizes.pop()


def get_fyers_client():
    client = SESSION_STATE.get("fyers")
    if client is not None:
        return client
    if fyersModel and SESSION_STATE.get("app_id") and SESSION_STATE.get("access_token"):
        client = fyersModel.FyersModel(
            client_id=SESSION_STATE["app_id"],
            is_async=False,
            token=SESSION_STATE["access_token"],
            log_path="",
        )
        SESSION_STATE["fyers"] = client
        return client
    raise HTTPException(
        status_code=503,
        detail="Fyers session is not authenticated. Complete Fyers Auth with auto-decipher link first.",
    )


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": APP_NAME,
        "static_ip": STATIC_IP,
        "fyers_authenticated": bool(SESSION_STATE.get("access_token")),
        "python_ai_configured": is_python_ai_configured(),
        "client_name": SESSION_STATE.get("client_name"),
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/fyers/auth/config")
def get_fyers_auth_config():
    """Returns non-secret Fyers env var status and generated login URL. Secret ID is never returned."""
    app_id = (os.getenv("FYERS_APP_ID") or "").strip()
    secret_configured = bool((os.getenv("FYERS_SECRET_ID") or "").strip())
    return_url = (os.getenv("FYERS_RETURN_URL") or "").strip()
    state = "ai_trading_bot_state"

    login_url = ""
    if app_id and return_url:
        qs = urlencode(
            {
                "client_id": app_id,
                "redirect_uri": return_url,
                "response_type": "code",
                "state": state,
            }
        )
        login_url = f"https://api-t1.fyers.in/api/v3/generate-authcode?{qs}"

    return {
        "app_id_configured": bool(app_id),
        "secret_id_configured": secret_configured,
        "return_url_configured": bool(return_url),
        "app_id": app_id,
        "return_url": return_url,
        "login_url": login_url,
    }


@app.post("/fyers/auth/decipher")
def decipher_redirect_link(payload: DecipherUrlPayload):
    result = decipher_fyers_url(payload.redirect_url)
    if not result["valid"]:
        raise HTTPException(status_code=400, detail=result.get("error", "Invalid redirect URL."))
    return result


@app.post("/fyers/auth/session")
def create_fyers_session(payload: FyersAuthPayload):
    if fyersModel is None:
        raise HTTPException(
            status_code=500,
            detail="fyers-apiv3 package is not installed. Run pip install -r requirements.txt.",
        )

    # Auto-decipher redirect_url if provided
    auth_code = (payload.auth_code or "").strip()
    state = (payload.state or "").strip()
    if payload.redirect_url:
        parsed = decipher_fyers_url(payload.redirect_url)
        if not parsed["valid"]:
            raise HTTPException(status_code=400, detail=parsed.get("error", "Could not decipher redirect URL."))
        auth_code = parsed["auth_code"]
        state = parsed["state"] or state

    if not auth_code:
        raise HTTPException(
            status_code=400,
            detail="Provide the full Fyers redirect URL (auto-deciphered) or auth_code.",
        )

    # Prefer environment variables FYERS_APP_ID, FYERS_SECRET_ID, FYERS_RETURN_URL
    app_id = (payload.app_id or os.getenv("FYERS_APP_ID") or "").strip()
    secret_id = (payload.secret_id or os.getenv("FYERS_SECRET_ID") or "").strip()
    return_url = (payload.return_url or os.getenv("FYERS_RETURN_URL") or "").strip()

    if not app_id or not secret_id or not return_url:
        raise HTTPException(
            status_code=400,
            detail="Missing FYERS_APP_ID, FYERS_SECRET_ID, or FYERS_RETURN_URL in environment variables or request.",
        )

    session = fyersModel.SessionModel(
        client_id=app_id,
        secret_key=secret_id,
        redirect_uri=return_url,
        response_type="code",
        grant_type="authorization_code",
    )
    session.set_token(auth_code)
    response = session.generate_token()

    if response.get("s") != "ok" or not response.get("access_token"):
        raise HTTPException(
            status_code=401,
            detail=response.get("message", "Fyers token exchange failed."),
        )

    access_token = response["access_token"]
    client = fyersModel.FyersModel(
        client_id=app_id,
        is_async=False,
        token=access_token,
        log_path="",
    )
    profile = client.get_profile()
    client_name = (
        profile.get("data", {}).get("name", "Fyers User")
        if isinstance(profile, dict)
        else "Fyers User"
    )

    SESSION_STATE["app_id"] = app_id
    SESSION_STATE["access_token"] = access_token
    SESSION_STATE["client_name"] = client_name
    SESSION_STATE["fyers"] = client

    return {
        "ok": True,
        "client_name": client_name,
        "state": state,
        "message": f"Authenticated {client_name} with Fyers API v3 (state: {state or 'none'}).",
    }


@app.get("/funds")
def get_funds():
    fyers = get_fyers_client()
    raw = fyers.funds()
    if raw.get("s") != "ok":
        raise HTTPException(status_code=502, detail=raw.get("message", "Unable to fetch Fyers funds."))

    items = {entry.get("title"): float(entry.get("equityAmount", 0)) for entry in raw.get("fund_limit", [])}
    total = items.get("Total Balance", 0.0)
    avail = items.get("Available Balance", 0.0)
    utilized = items.get("Utilized Amount", 0.0)
    collateral = items.get("Collaterals", 0.0)
    realized = items.get("Realized Profit and Loss", 0.0)
    clear_bal = items.get("Clear Balance", total)
    util_pct = round((utilized / total) * 100, 1) if total > 0 else 0.0

    return {
        "totalBalance": total,
        "availableMargin": avail,
        "utilizedMargin": utilized,
        "collateralMargin": collateral,
        "realizedPnl": realized,
        "unrealizedPnl": 0.0,
        "clearBalance": clear_bal,
        "marginUtilizationPct": util_pct,
    }


@app.get("/positions")
def get_positions():
    fyers = get_fyers_client()
    raw = fyers.positions()
    if raw.get("s") != "ok":
        raise HTTPException(status_code=502, detail=raw.get("message", "Unable to fetch Fyers positions."))

    positions = []
    for idx, p in enumerate(raw.get("netPositions", [])):
        net_qty = int(p.get("netQty", 0))
        if net_qty == 0 and float(p.get("realized_profit", 0)) == 0:
            continue
        positions.append(
            {
                "id": p.get("id", f"pos-{idx}"),
                "symbol": p.get("symbol", ""),
                "exchange": "NFO" if ":" in p.get("symbol", "") else "NSE",
                "product": p.get("productType", "MARGIN"),
                "side": "BUY" if net_qty >= 0 else "SELL",
                "qty": abs(net_qty),
                "lotSize": int(p.get("lotSize", 1)),
                "avgPrice": float(p.get("netAvg", 0)),
                "ltp": float(p.get("ltp", 0)),
                "realizedPnl": float(p.get("realized_profit", 0)),
                "unrealizedPnl": float(p.get("unrealized_profit", 0)),
                "expiry": "",
            }
        )
    return {"positions": positions}


@app.get("/market/quotes")
def get_market_quotes():
    fyers = get_fyers_client()
    symbols = [
        "NSE:NIFTY50-INDEX",
        "NSE:NIFTYBANK-INDEX",
        "BSE:SENSEX-INDEX",
        "NSE:MIDCPNIFTY-INDEX",
        "NSE:INDIAVIX-INDEX",
    ]
    raw = fyers.quotes(data={"symbols": ",".join(symbols)})
    if raw.get("s") != "ok":
        raise HTTPException(status_code=502, detail=raw.get("message", "Unable to fetch market quotes."))

    tickers = []
    for row in raw.get("d", []):
        v = row.get("v", {})
        sym = row.get("n", "")
        tickers.append(
            {
                "id": sym.lower().replace(":", "_"),
                "symbol": sym,
                "displayName": v.get("short_name", sym),
                "price": float(v.get("lp", 0)),
                "change": float(v.get("ch", 0)),
                "changePct": float(v.get("chp", 0)),
                "currency": "PTS",
                "category": "volatility" if "VIX" in sym else "india-index",
            }
        )
    return {"tickers": tickers}


@app.get("/market/intraday")
async def get_market_intraday():
    fyers = get_fyers_client()
    today = datetime.now().strftime("%Y-%m-%d")

    def _fetch(symbol: str):
        return fyers.history(
            data={
                "symbol": symbol,
                "resolution": "30",
                "date_format": "1",
                "range_from": today,
                "range_to": today,
                "cont_flag": "1",
            }
        )

    nifty_hist, vix_hist = await asyncio.gather(
        asyncio.to_thread(_fetch, "NSE:NIFTY50-INDEX"),
        asyncio.to_thread(_fetch, "NSE:INDIAVIX-INDEX"),
    )
    nifty_candles = nifty_hist.get("candles", []) if isinstance(nifty_hist, dict) else []
    vix_map = {
        c[0]: float(c[4]) for c in (vix_hist.get("candles", []) if isinstance(vix_hist, dict) else [])
    }
    series = [
        {
            "time": datetime.fromtimestamp(c[0]).strftime("%H:%M"),
            "nifty": float(c[4]),
            "vix": vix_map.get(c[0], 0.0),
        }
        for c in nifty_candles
    ]
    return {"series": series}


@app.get("/market/iron-condor/{symbol}")
async def get_iron_condor_metrics(
    symbol: str,
    trading_date: str = "",
    expiry_date: str = "",
    include_ai: bool = Query(default=False),
):
    """
    Fetches live Fyers daily history, quotes, and option chain concurrently,
    runs vectorized NumPy/Pandas quantitative engine, and optionally delegates
    concurrently to the Python Gemini LLM engine for single-trip responses.
    """
    fyers = get_fyers_client()
    clean_sym = symbol.upper().strip()
    fyers_symbol = clean_sym if ":" in clean_sym else f"NSE:{clean_sym}-EQ"
    end_date = trading_date or datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.fromisoformat(end_date) - timedelta(days=200)).strftime("%Y-%m-%d")

    def _fetch_quotes():
        return fyers.quotes(data={"symbols": f"{fyers_symbol},NSE:NIFTY50-INDEX"})

    def _fetch_history():
        return fyers.history(
            data={
                "symbol": fyers_symbol,
                "resolution": "D",
                "date_format": "1",
                "range_from": start_date,
                "range_to": end_date,
                "cont_flag": "1",
            }
        )

    def _fetch_optionchain():
        return fyers.optionchain(data={"symbol": fyers_symbol, "strikecount": 10, "timestamp": ""})

    # Concurrent I/O fetch to Fyers for minimum latency
    quotes_resp, hist_resp, oc_resp = await asyncio.gather(
        asyncio.to_thread(_fetch_quotes),
        asyncio.to_thread(_fetch_history),
        asyncio.to_thread(_fetch_optionchain),
    )

    if quotes_resp.get("s") != "ok":
        raise HTTPException(status_code=502, detail=quotes_resp.get("message", "Unable to fetch live quotes."))
    if hist_resp.get("s") != "ok":
        raise HTTPException(status_code=502, detail=hist_resp.get("message", "Unable to fetch historical candles."))

    stock_quote: Dict[str, Any] = {}
    nifty_quote: Dict[str, Any] = {}
    for item in quotes_resp.get("d", []):
        name = item.get("n", "")
        v = item.get("v", {})
        if "NIFTY50-INDEX" in name:
            nifty_quote = v
        else:
            stock_quote = v

    spot = float(stock_quote.get("lp", 0) or 0)
    if spot <= 0:
        raise HTTPException(status_code=502, detail=f"Live spot price unavailable for {fyers_symbol}.")

    company_name = stock_quote.get("short_name") or clean_sym
    option_chain_raw = oc_resp.get("data", {}).get("optionsChain", []) if isinstance(oc_resp, dict) else []
    # Index/underlying quote responses may not contain lot_size. Resolve it from
    # the exact option symbols in the live chain and FYERS NSE_FO Symbol Master.
    lot_size = _resolve_fyers_option_lot_size(option_chain_raw, clean_sym)
    daily_candles = hist_resp.get("candles", [])

    try:
        snapshot, quant_ms = await asyncio.to_thread(
            compute_iron_condor_snapshot,
            symbol=clean_sym,
            company_name=company_name,
            sector="NSE F&O",
            spot=spot,
            lot_size=lot_size,
            trading_date=end_date,
            expiry_date=expiry_date or end_date,
            daily_candles=daily_candles,
            nifty_quote=nifty_quote,
            option_chain_raw=option_chain_raw,
        )
        snapshot["lotSizeSource"] = "FYERS NSE_FO Symbol Master"
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if include_ai and is_python_ai_configured():
        try:
            ai_report, llm_ms = await asyncio.to_thread(evaluate_iron_condor_python_ai, snapshot)
            snapshot["aiReport"] = ai_report
            snapshot["engineMeta"]["llmComputeMs"] = llm_ms
        except Exception as exc:
            snapshot["aiError"] = str(exc)

    return snapshot


@app.post("/ai/evaluate-strategy")
async def api_evaluate_strategy(payload: EvaluatePayload):
    if not is_python_ai_configured():
        raise HTTPException(
            status_code=503,
            detail="Python GEMINI_API_KEY not configured on FastAPI host.",
        )
    try:
        result, _ = await asyncio.to_thread(evaluate_strategy_python_ai, payload.model_dump())
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ai/evaluate-iron-condor")
async def api_evaluate_iron_condor(payload: IronCondorAiPayload):
    if not is_python_ai_configured():
        raise HTTPException(
            status_code=503,
            detail="Python GEMINI_API_KEY not configured on FastAPI host.",
        )
    try:
        result, _ = await asyncio.to_thread(evaluate_iron_condor_python_ai, payload.snapshot)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/evaluate")
async def evaluate_conditions(payload: EvaluatePayload):
    """Unified endpoint running Python calculations + optional Python LLM evaluation."""
    if payload.strategy.lower() == "iron condor":
        return await get_iron_condor_metrics(
            symbol=payload.symbol,
            trading_date=payload.tradingDate or "",
            expiry_date=payload.expiryDate or "",
            include_ai=True,
        )
    return await api_evaluate_strategy(payload)




def _request_fyers_history(client: Any, *, data: Dict[str, Any]) -> Any:
    """Call FYERS history safely if an instance attribute shadows the SDK method."""
    instance_method = getattr(client, "history", None)
    if callable(instance_method):
        return instance_method(data=data)

    # Resolve the SDK method on its class if a wrapper has shadowed the instance name.
    class_method = getattr(type(client), "history", None)
    if callable(class_method):
        return class_method(client, data=data)

    raise TypeError(
        "FYERS history endpoint is not callable: "
        f"client={type(client).__name__}, instance_attribute_type={type(instance_method).__name__}."
    )


# MACD & Stochastics scanner background job state.
_MACD_STOCH_SCAN: Dict[str, Any] = {
    "job_id": None,
    "status": "idle",
    "progress": 0,
    "total": 0,
    "scanned": 0,
    "matched": 0,
    "failed": 0,
    "results": [],
    "downtrend_results": [],
    "errors": [],
    "started_at": None,
    "completed_at": None,
    "message": "Scanner has not been started.",
}
_MACD_STOCH_TASK: Optional[asyncio.Task] = None
# FYERS Prime Data API limits: 10 requests/second and 500 requests/minute.
# 0.125s spacing targets 8 requests/second (480/minute), leaving headroom.
_MACD_STOCH_REQUEST_INTERVAL = max(
    0.125, float(os.getenv("FYERS_HISTORY_REQUEST_INTERVAL_SECONDS", "0.125"))
)
_MACD_STOCH_BATCH_SIZE = 10
def _fetch_nifty500_symbols() -> List[str]:
    """Fetch the current official Nifty 500 constituents; fail closed on bad data."""
    urls = (
        "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
        "Accept": "text/csv,application/csv,*/*",
        "Referer": "https://www.niftyindices.com/",
    }
    errors = []
    for url in urls:
        try:
            request = Request(url, headers=headers)
            with urlopen(request, timeout=20) as response:
                payload = response.read().decode("utf-8-sig")
            rows = csv.DictReader(io.StringIO(payload))
            if not rows.fieldnames or "Symbol" not in rows.fieldnames:
                raise ValueError("Nifty 500 CSV does not contain the expected Symbol column.")
            symbols = {
                str(row.get("Symbol", "")).strip().upper()
                for row in rows
                if str(row.get("Symbol", "")).strip()
                and str(row.get("Series", "EQ")).strip().upper() in {"EQ", "BE"}
            }
            if len(symbols) < 450:
                raise ValueError(f"Nifty 500 constituent CSV returned only {len(symbols)} valid symbols.")
            return sorted(symbols)
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Unable to retrieve a valid official Nifty 500 constituent list. " + " | ".join(errors))


def _fetch_macd_scanner_universe() -> tuple[List[str], Dict[str, int]]:
    """Return the deduplicated union of Nifty 500 and current FYERS stock F&O underlyings."""
    nifty500 = set(_fetch_nifty500_symbols())
    master = _load_fyers_fo_symbol_master("NSE")
    fno = set()
    excluded_indices = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}
    expiry_pattern = re.compile(r"^([A-Z0-9&-]+?)(?=\d{2}[A-Z]{3})")
    for ticker in master:
        raw = str(ticker).split(":", 1)[-1].upper()
        match = expiry_pattern.search(raw)
        if match:
            underlying = match.group(1).strip("-")
            if underlying and underlying not in excluded_indices:
                fno.add(underlying)
    if not fno:
        raise RuntimeError("FYERS NSE_FO Symbol Master did not yield any stock option underlyings.")
    combined = sorted(nifty500 | fno)
    return combined, {
        "nifty500": len(nifty500),
        "fno": len(fno),
        "overlap": len(nifty500 & fno),
        "total": len(combined),
    }


async def _run_macd_stochastics_scan() -> None:
    """Run a rate-limited F&O stock scan without holding the browser request open."""
    global _MACD_STOCH_SCAN
    state = _MACD_STOCH_SCAN
    try:
        symbols, universe_counts = await asyncio.to_thread(_fetch_macd_scanner_universe)
        state.update(
            {
                "total": len(symbols),
                "universe_counts": universe_counts,
                "message": (
                    f"Scanning the deduplicated union of {universe_counts['nifty500']} Nifty 500 stocks "
                    f"and {universe_counts['fno']} FYERS F&O stocks ({universe_counts['overlap']} overlaps): "
                    f"{len(symbols)} unique symbols. History requests remain sequential and rate-limited."
                ),
            }
        )
        fyers = get_fyers_client()
        # FYERS rejects current/future range_to values. Use the last completed calendar day.
        end_day = datetime.now().date() - timedelta(days=1)
        start_day = end_day - timedelta(days=430)
        # FYERS daily history supports up to 366 calendar days per request.
        windows = []
        cursor = start_day
        while cursor <= end_day:
            window_end = min(cursor + timedelta(days=365), end_day)
            windows.append((cursor.isoformat(), window_end.isoformat()))
            cursor = window_end + timedelta(days=1)

        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        requests_made = 0
        total_batches = (len(symbols) + _MACD_STOCH_BATCH_SIZE - 1) // _MACD_STOCH_BATCH_SIZE
        for batch_start in range(0, len(symbols), _MACD_STOCH_BATCH_SIZE):
            batch_symbols = symbols[batch_start:batch_start + _MACD_STOCH_BATCH_SIZE]
            batch_number = batch_start // _MACD_STOCH_BATCH_SIZE + 1
            for symbol_offset, symbol in enumerate(batch_symbols, start=1):
                index = batch_start + symbol_offset
                all_candles: Dict[int, List[Any]] = {}
                for range_from, range_to in windows:
                    if requests_made:
                        await asyncio.sleep(_MACD_STOCH_REQUEST_INTERVAL)
                    try:
                        response = await asyncio.to_thread(
                            _request_fyers_history,
                            fyers,
                            data={
                                "symbol": f"NSE:{symbol}-EQ",
                                "resolution": "D",
                                "date_format": "1",
                                "range_from": range_from,
                                "range_to": range_to,
                                "cont_flag": "1",
                            },
                        )
                        requests_made += 1
                        if isinstance(response, dict) and response.get("s") == "ok":
                            for candle in response.get("candles", []):
                                if isinstance(candle, list) and len(candle) >= 6:
                                    all_candles[int(candle[0])] = candle[:6]
                        else:
                            errors.append(
                                {
                                    "symbol": symbol,
                                    "message": str(response.get("message", "FYERS history request failed"))
                                    if isinstance(response, dict) else "Invalid FYERS history response",
                                }
                            )
                    except Exception as exc:
                        requests_made += 1
                        errors.append({"symbol": symbol, "message": str(exc)[:300]})

                candles = [all_candles[key] for key in sorted(all_candles)]
                try:
                    row = await asyncio.to_thread(compute_macd_stochastics_scan_row, symbol, candles, "uptrend")
                    if row:
                        results.append(row)
                    down_row = await asyncio.to_thread(compute_macd_stochastics_scan_row, symbol, candles, "downtrend")
                    if down_row:
                        state.setdefault("downtrend_results", []).append(down_row)

                    # Session VWAP from actual 5-minute FYERS candles for matched stocks.
                    if row or down_row:
                        vwap_candles = []
                        today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
                        vwap_ranges = [
                            (today.isoformat(), today.isoformat()),
                            ((today - timedelta(days=7)).isoformat(), (today - timedelta(days=1)).isoformat()),
                        ]
                        for vwap_from, vwap_to in vwap_ranges:
                            if requests_made:
                                await asyncio.sleep(_MACD_STOCH_REQUEST_INTERVAL)
                            try:
                                vwap_response = await asyncio.to_thread(
                                    _request_fyers_history,
                            fyers,
                                    data={
                                        "symbol": f"NSE:{symbol}-EQ",
                                        "resolution": "5",
                                        "date_format": "1",
                                        "range_from": vwap_from,
                                        "range_to": vwap_to,
                                        "cont_flag": "1",
                                    },
                                )
                                requests_made += 1
                                if isinstance(vwap_response, dict) and vwap_response.get("s") == "ok":
                                    vwap_candles = [x for x in vwap_response.get("candles", []) if isinstance(x, list) and len(x) >= 6]
                                if vwap_candles:
                                    break
                            except Exception as vwap_exc:
                                requests_made += 1
                                errors.append({"symbol": symbol, "message": f"Session VWAP history: {str(vwap_exc)[:200]}"})
                        if vwap_candles:
                            parsed = []
                            for candle in vwap_candles:
                                try:
                                    local_dt = datetime.fromtimestamp(float(candle[0]), timezone.utc).astimezone(ZoneInfo("Asia/Kolkata"))
                                    high, low, close, volume = map(float, (candle[2], candle[3], candle[4], candle[5]))
                                    if volume > 0 and all(math.isfinite(x) for x in (high, low, close, volume)):
                                        parsed.append((local_dt.date(), (high + low + close) / 3.0, volume))
                                except (TypeError, ValueError, OverflowError):
                                    continue
                            if parsed:
                                latest_vwap_date = max(item[0] for item in parsed)
                                session_rows = [item for item in parsed if item[0] == latest_vwap_date]
                                total_volume = sum(item[2] for item in session_rows)
                                if total_volume > 0:
                                    session_vwap = sum(item[1] * item[2] for item in session_rows) / total_volume
                                    for target_row in (row, down_row):
                                        if target_row:
                                            target_row["sessionVwap"] = round(session_vwap, 2)
                                            target_row["sessionVwapDate"] = latest_vwap_date.isoformat()
                except Exception as exc:
                    errors.append({"symbol": symbol, "message": f"Indicator calculation: {str(exc)[:250]}"})

                state.update(
                    {
                        "scanned": index,
                        "progress": round(index / max(len(symbols), 1) * 100, 1),
                        "matched": len(results),
                        "failed": len(errors),
                        "results": results,
                        "downtrendResults": state.get("downtrend_results", []),
                        "errors": errors[-50:],
                        "message": (
                            f"Processed {index}/{len(symbols)} stocks; {len(results)} qualified. "
                            f"Sequential history requests; minimum {_MACD_STOCH_REQUEST_INTERVAL:.3f}s pacing."
                        ),
                    }
                )

        # Fetch live quote snapshots in bulk so the UI never substitutes
        # fabricated zero prices or zero-percent changes for missing fields.
        quote_map: Dict[str, Dict[str, float]] = {}
        # Prime's 1,000-symbol endpoint is quotes_v2 and accepts a LIST.
        # The ordinary quotes() endpoint is limited to 50 comma-separated symbols.
        quote_batch_size = 1000 if callable(getattr(fyers, "quotes_v2", None)) else 50
        for quote_start in range(0, len(symbols), quote_batch_size):
            quote_symbols = symbols[quote_start:quote_start + quote_batch_size]
            expected_names = {f"NSE:{name}-EQ": name for name in quote_symbols}
            if requests_made:
                await asyncio.sleep(_MACD_STOCH_REQUEST_INTERVAL)
            try:
                if callable(getattr(fyers, "quotes_v2", None)):
                    quote_response = await asyncio.to_thread(
                        fyers.quotes_v2,
                        data={"symbols": list(expected_names.keys())},
                    )
                else:
                    quote_response = await asyncio.to_thread(
                        fyers.quotes,
                        data={"symbols": ",".join(expected_names.keys())},
                    )
                requests_made += 1
                if isinstance(quote_response, dict) and quote_response.get("s") == "ok":
                    for quote_row in quote_response.get("d", []):
                        if not isinstance(quote_row, dict) or quote_row.get("s") != "ok":
                            continue
                        exact_symbol = str(quote_row.get("n", "")).strip()
                        quote_name = expected_names.get(exact_symbol)
                        if not quote_name:
                            # Never attach a quote by array position or fuzzy name.
                            continue
                        values = quote_row.get("v", {})
                        try:
                            ltp = float(values.get("lp"))
                            change_pct = float(values.get("chp"))
                        except (TypeError, ValueError):
                            continue
                        if not (math.isfinite(ltp) and ltp > 0 and math.isfinite(change_pct)):
                            continue
                        quote_map[quote_name] = {
                            "spotPrice": round(ltp, 2),
                            "changePct": round(change_pct, 2),
                        }
                else:
                    errors.append({
                        "symbol": "QUOTE_BATCH",
                        "message": str(quote_response.get("message", "FYERS quotes request failed"))[:300]
                        if isinstance(quote_response, dict) else "Invalid FYERS quotes response",
                    })
            except Exception as exc:
                requests_made += 1
                errors.append({"symbol": "QUOTE_BATCH", "message": str(exc)[:300]})

        for result_row in results + state.get("downtrend_results", []):
            quote = quote_map.get(result_row["symbol"])
            if quote:
                result_row.update(quote)
            else:
                result_row["spotPrice"] = None
                result_row["changePct"] = None

            is_uptrend = result_row.get("trendDirection") == "uptrend"
            spot = result_row.get("spotPrice")
            vwap = result_row.get("sessionVwap")
            ema20 = result_row.get("ema20")
            ema50 = result_row.get("ema50")
            result_row["priceVsVwap"] = (
                (spot > vwap if is_uptrend else spot < vwap)
                if spot is not None and vwap is not None else None
            )
            result_row["emaTrendAligned"] = (
                (ema20 > ema50 if is_uptrend else ema20 < ema50)
                if ema20 is not None and ema50 is not None else None
            )

        results.sort(key=lambda item: (-item["weeklyMacd"], item["symbol"]))
        state.get("downtrend_results", []).sort(
            key=lambda item: (item["weeklyMacd"], -item["dailyStochK"], -item["dailyStochD"], item["symbol"])
        )
        state.update(
            {
                "status": "completed",
                "progress": 100,
                "results": results,
                "downtrend_results": state.get("downtrend_results", []),
                "matched": len(results) + len(state.get("downtrend_results", [])),
                "failed": len(errors),
                "errors": errors[-50:],
                "completed_at": datetime.utcnow().isoformat(),
                "message": f"Scan completed. {len(results)} uptrend pullback and {len(state.get('downtrend_results', []))} downtrend bounce candidates matched FYERS rules.",
            }
        )
    except Exception as exc:
        state.update(
            {
                "status": "failed",
                "message": str(exc),
                "completed_at": datetime.utcnow().isoformat(),
            }
        )


@app.get("/scanner/macd-stochastics")
async def get_macd_stochastics_scanner():
    """
    Start the NSE F&O stock scan on first request; subsequent requests return
    live progress and, once complete, the Uptrend stocks result table.
    """
    global _MACD_STOCH_TASK
    if _MACD_STOCH_SCAN["status"] in {"idle", "failed"} or (
        _MACD_STOCH_SCAN["status"] == "completed"
        and _MACD_STOCH_SCAN.get("started_at") is None
    ):
        _MACD_STOCH_SCAN.update(
            {
                "job_id": str(uuid.uuid4()),
                "status": "running",
                "progress": 0,
                "scanned": 0,
                "matched": 0,
                "failed": 0,
                "results": [],
                "downtrend_results": [],
                "errors": [],
                "started_at": datetime.utcnow().isoformat(),
                "completed_at": None,
                "message": "Starting NSE F&O MACD & Stochastics scan.",
            }
        )
        _MACD_STOCH_TASK = asyncio.create_task(_run_macd_stochastics_scan())
    return {
        "scanner": "MACD & Stochastics",
        "tableName": "Uptrend Pullbacks and Downtrend Bounce Candidates",
        "universe": "Nifty 500 constituents plus all current FYERS NSE F&O stock underlyings, deduplicated",
        "criteria": ["Weekly MACD(12,26,9) > 0 on last completed week", "Daily Stochastic strict <=20/20; relaxed <=30/35", "Daily BBWP strict 15-75; relaxed 10-85", "Daily PVO strict >+3%; relaxed >0%", "Weekly MACD >0 for uptrend; <0 for downtrend. Downtrend bounce: Stoch K/D >=80, BBWP 15-75, PVO >+3%"],
        "jobId": _MACD_STOCH_SCAN.get("job_id"),
        "status": _MACD_STOCH_SCAN["status"],
        "progressPct": _MACD_STOCH_SCAN["progress"],
        "scanned": _MACD_STOCH_SCAN["scanned"],
        "total": _MACD_STOCH_SCAN["total"],
        "universeCounts": _MACD_STOCH_SCAN.get("universe_counts", {}),
        "matched": _MACD_STOCH_SCAN["matched"],
        "failed": _MACD_STOCH_SCAN["failed"],
        "results": _MACD_STOCH_SCAN["results"],
        "downtrendResults": _MACD_STOCH_SCAN.get("downtrend_results", []),
        "downtrendCount": len(_MACD_STOCH_SCAN.get("downtrend_results", [])),
        "errors": _MACD_STOCH_SCAN["errors"],
        "strictCount": sum(1 for row in _MACD_STOCH_SCAN["results"] if row.get("matchType") == "strict"),
        "relaxedCount": sum(1 for row in _MACD_STOCH_SCAN["results"] if row.get("matchType") == "relaxed"),
        "relaxedRules": ["Stoch %K <=30 and %D <=35", "BBWP 10-85", "PVO >0%"],
        "message": _MACD_STOCH_SCAN["message"],
        "startedAt": _MACD_STOCH_SCAN["started_at"],
        "completedAt": _MACD_STOCH_SCAN["completed_at"],
    }


# Backward-compatible alias: the currently deployed frontend sends POST to the base path.
@app.post("/scanner/macd-stochastics")
@app.post("/scanner/macd-stochastics/start")
async def restart_macd_stochastics_scanner():
    """Explicitly restart a completed or running scan."""
    global _MACD_STOCH_TASK
    if _MACD_STOCH_TASK and not _MACD_STOCH_TASK.done():
        # Idempotent start: return the active job rather than failing with HTTP 409.
        return {
            "scanner": "MACD & Stochastics",
            "tableName": "Uptrend stocks",
            "universe": "Nifty 500 constituents plus all current FYERS NSE F&O stock underlyings, deduplicated",
            "criteria": ["Weekly MACD(12,26,9) > 0 on last completed week", "Daily Stochastic strict <=20/20; relaxed <=30/35", "Daily BBWP strict 15-75; relaxed 10-85", "Daily PVO strict >+3%; relaxed >0%", "Weekly MACD >0 remains mandatory"],
            "jobId": _MACD_STOCH_SCAN.get("job_id"),
            "status": _MACD_STOCH_SCAN["status"],
            "progressPct": _MACD_STOCH_SCAN["progress"],
            "scanned": _MACD_STOCH_SCAN["scanned"],
            "total": _MACD_STOCH_SCAN["total"],
            "matched": _MACD_STOCH_SCAN["matched"],
            "failed": _MACD_STOCH_SCAN["failed"],
            "results": _MACD_STOCH_SCAN["results"],
            "downtrendResults": _MACD_STOCH_SCAN.get("downtrend_results", []),
            "downtrendCount": len(_MACD_STOCH_SCAN.get("downtrend_results", [])),
            "errors": _MACD_STOCH_SCAN["errors"],
            "strictCount": sum(1 for row in _MACD_STOCH_SCAN["results"] if row.get("matchType") == "strict"),
        "relaxedCount": sum(1 for row in _MACD_STOCH_SCAN["results"] if row.get("matchType") == "relaxed"),
        "relaxedRules": ["Stoch %K <=30 and %D <=35", "BBWP 10-85", "PVO >0%"],
            "message": _MACD_STOCH_SCAN["message"],
            "startedAt": _MACD_STOCH_SCAN["started_at"],
            "completedAt": _MACD_STOCH_SCAN["completed_at"],
        }
    _MACD_STOCH_SCAN.update(
        {
            "job_id": str(uuid.uuid4()),
            "status": "running",
            "progress": 0,
            "scanned": 0,
            "matched": 0,
            "failed": 0,
            "results": [],
            "downtrend_results": [],
            "errors": [],
            "started_at": datetime.utcnow().isoformat(),
            "completed_at": None,
            "message": "Restarting NSE F&O MACD & Stochastics scan.",
        }
    )
    _MACD_STOCH_TASK = asyncio.create_task(_run_macd_stochastics_scan())
    return {"jobId": _MACD_STOCH_SCAN["job_id"], "status": "running", "message": _MACD_STOCH_SCAN["message"]}



# Volume Profile scanner — independent background job.
_VOLUME_PROFILE_SCAN: Dict[str, Any] = {"status":"idle","progress":0,"scanned":0,"total":500,"matched":0,"failed":0,"uptrend":[],"downtrend":[],"scan_diagnostics":[],"atr5_above_atr20_pass_count":0,"downside_range_expansion_pass_count":0,"both_new_checks_pass_count":0,"errors":[],"message":"Scanner has not been started."}
_VOLUME_PROFILE_TASK: Optional[asyncio.Task] = None
_VOLUME_PROFILE_INTERVAL = max(3.1, float(os.getenv("FYERS_VOLUME_PROFILE_REQUEST_INTERVAL_SECONDS","3.1")))

def _is_market_open_ist() -> bool:
    now=datetime.now(ZoneInfo("Asia/Kolkata"))
    return now.weekday()<5 and (now.hour,now.minute)>=(9,15) and (now.hour,now.minute)<(15,30)

async def _run_volume_profile_scan() -> None:
    state=_VOLUME_PROFILE_SCAN
    try:
        symbols=await asyncio.to_thread(_fetch_nifty500_symbols)
        symbols=symbols[:500]
        state.update({"total":len(symbols),"message":f"Preparing FYERS history for {len(symbols)} official Nifty 500 constituents."})
        fyers=get_fyers_client()
        today_ist=datetime.now(ZoneInfo("Asia/Kolkata")).date()
        market_open=_is_market_open_ist()
        end_day=today_ist if market_open else today_ist-timedelta(days=1)
        # Intraday history uses a 100-day window; daily history uses one year.
        start_day=end_day-timedelta(days=100 if market_open else 365)
        up=[]; down=[]; diagnostics=[]; errors=[]; requests_made=0
        market_open=_is_market_open_ist()
        scan_timeframe="30" if market_open else "D"
        # Intraday 30-minute candles while NSE is open; daily candles after close,
        # on weekends and exchange holidays. Use the appropriate FYERS history interval.
        if market_open:
            start_day=end_day-timedelta(days=100)
        else:
            start_day=end_day-timedelta(days=365)
        quote_map={}
        if market_open:
            quote_batch_size=1000 if callable(getattr(fyers,"quotes_v2",None)) else 50
            for qstart in range(0,len(symbols),quote_batch_size):
                qsymbols=[f"NSE:{s}-EQ" for s in symbols[qstart:qstart+quote_batch_size]]
                try:
                    if callable(getattr(fyers,"quotes_v2",None)):
                        q=await asyncio.to_thread(fyers.quotes_v2,data={"symbols":qsymbols})
                    else:
                        q=await asyncio.to_thread(fyers.quotes,data={"symbols":",".join(qsymbols)})
                    requests_made+=1
                    if isinstance(q,dict) and q.get("s")=="ok":
                        for item in q.get("d",[]):
                            if isinstance(item,dict) and item.get("s")=="ok":
                                try:
                                    lp=float(item.get("v",{}).get("lp"))
                                    if lp>0: quote_map[str(item.get("n","")).removesuffix("-EQ").split(":")[-1]]=lp
                                except (TypeError,ValueError): pass
                except Exception as exc:
                    errors.append({"symbol":"QUOTE_BATCH","message":str(exc)[:200]})
        for idx,symbol in enumerate(symbols,1):
            if requests_made: await asyncio.sleep(_VOLUME_PROFILE_INTERVAL)
            try:
                raw=await asyncio.to_thread(_request_fyers_history,fyers,data={"symbol":f"NSE:{symbol}-EQ","resolution":scan_timeframe,"date_format":"1","range_from":start_day.isoformat(),"range_to":end_day.isoformat(),"cont_flag":"1"})
                requests_made+=1
                if not isinstance(raw,dict) or raw.get("s")!="ok":
                    raise RuntimeError(str(raw.get("message","FYERS history request failed")) if isinstance(raw,dict) else "Invalid FYERS response")
                live_price=quote_map.get(symbol)
                if market_open and live_price is None: raise RuntimeError("Live FYERS quote unavailable; excluded instead of using stale candle close.")
                candles=raw.get("candles",[])
                diagnostic=calculate_volume_profile_diagnostics(symbol,candles,quote_ltp=live_price,market_open=market_open,timeframe=scan_timeframe)
                diagnostics.append(diagnostic)
                row=calculate_volume_profile_row(symbol,candles,quote_ltp=live_price,market_open=market_open,timeframe=scan_timeframe)
                if row:
                    (up if row["trend"]=="UPTREND" else down).append(row)
            except Exception as exc:
                requests_made+=0
                diagnostics.append({"symbol":symbol,"priceBelowPreviousDayVAL":"FAIL","bearishSupertrend":"FAIL","ema20BelowEma50":"FAIL","atrDataAvailable":"NO","volumeProfilesAvailable":"NO","atr5AboveAtr20":"FAIL","downsideRangeExpansion":"FAIL","rangeExpansionProfiles":[],"dataError":str(exc)[:220]})
                errors.append({"symbol":symbol,"message":str(exc)[:220]})
            atr_pass_count=sum(1 for d in diagnostics if d.get("atr5AboveAtr20")=="PASS")
            range_pass_count=sum(1 for d in diagnostics if d.get("downsideRangeExpansion")=="PASS")
            both_pass_count=sum(1 for d in diagnostics if d.get("atr5AboveAtr20")=="PASS" and d.get("downsideRangeExpansion")=="PASS")
            state.update({"scanned":idx,"progress":round(idx/max(len(symbols),1)*100,1),"matched":len(up)+len(down),"failed":len(errors),"uptrend":up,"downtrend":down,"scan_diagnostics":diagnostics,"atr5_above_atr20_pass_count":atr_pass_count,"downside_range_expansion_pass_count":range_pass_count,"both_new_checks_pass_count":both_pass_count,"errors":errors[-50:],"message":f"Processed {idx}/{len(symbols)} stocks · {len(up)} uptrend · {len(down)} downtrend · {both_pass_count} pass both new checks. FYERS request pacing: {_VOLUME_PROFILE_INTERVAL:.1f}s."})
        up.sort(key=lambda x:x["symbol"]); down.sort(key=lambda x:x["symbol"])
        atr_pass_count=sum(1 for d in diagnostics if d.get("atr5AboveAtr20")=="PASS")
        range_pass_count=sum(1 for d in diagnostics if d.get("downsideRangeExpansion")=="PASS")
        both_pass_count=sum(1 for d in diagnostics if d.get("atr5AboveAtr20")=="PASS" and d.get("downsideRangeExpansion")=="PASS")
        state.update({"status":"completed","progress":100,"scanned":len(symbols),"matched":len(up)+len(down),"failed":len(errors),"uptrend":up,"downtrend":down,"scan_diagnostics":diagnostics,"atr5_above_atr20_pass_count":atr_pass_count,"downside_range_expansion_pass_count":range_pass_count,"both_new_checks_pass_count":both_pass_count,"errors":errors[-50:],"completed_at":datetime.utcnow().isoformat(),"message":f"Scan completed: {len(up)} uptrend, {len(down)} downtrend; {atr_pass_count} ATR5>ATR20, {range_pass_count} downside range expansion, {both_pass_count} pass both new checks."})
    except Exception as exc:
        state.update({"status":"failed","message":str(exc),"completed_at":datetime.utcnow().isoformat()})

@app.get("/scanner/volume-profile")
async def get_volume_profile_scanner():
    global _VOLUME_PROFILE_TASK
    if _VOLUME_PROFILE_SCAN["status"] in {"idle","failed"}:
        _VOLUME_PROFILE_SCAN.update({"status":"running","progress":0,"scanned":0,"matched":0,"failed":0,"uptrend":[],"downtrend":[],"scan_diagnostics":[],"atr5_above_atr20_pass_count":0,"downside_range_expansion_pass_count":0,"both_new_checks_pass_count":0,"errors":[],"message":"Starting Volume Profile scanner."})
        _VOLUME_PROFILE_TASK=asyncio.create_task(_run_volume_profile_scan())
    return {"scanner":"Volume Profile","status":_VOLUME_PROFILE_SCAN["status"],"progressPct":_VOLUME_PROFILE_SCAN["progress"],"scanned":_VOLUME_PROFILE_SCAN["scanned"],"total":_VOLUME_PROFILE_SCAN["total"],"matched":_VOLUME_PROFILE_SCAN["matched"],"failed":_VOLUME_PROFILE_SCAN["failed"],"uptrend":_VOLUME_PROFILE_SCAN["uptrend"],"downtrend":_VOLUME_PROFILE_SCAN["downtrend"],"scanDiagnostics":_VOLUME_PROFILE_SCAN.get("scan_diagnostics",[]),"atr5AboveAtr20PassCount":_VOLUME_PROFILE_SCAN.get("atr5_above_atr20_pass_count",0),"downsideRangeExpansionPassCount":_VOLUME_PROFILE_SCAN.get("downside_range_expansion_pass_count",0),"bothNewChecksPassCount":_VOLUME_PROFILE_SCAN.get("both_new_checks_pass_count",0),"errors":_VOLUME_PROFILE_SCAN["errors"],"message":_VOLUME_PROFILE_SCAN["message"],"requestIntervalSeconds":_VOLUME_PROFILE_INTERVAL,"timeframe":"30-minute" if _is_market_open_ist() else "Daily","profileMethod":"Estimated volume-at-price: candle volume is distributed uniformly across its high-low range."}

@app.post("/scanner/volume-profile/start")
async def restart_volume_profile_scanner():
    global _VOLUME_PROFILE_TASK
    if _VOLUME_PROFILE_TASK and not _VOLUME_PROFILE_TASK.done():
        return {"status":"running","message":"Volume Profile scan is already running."}
    _VOLUME_PROFILE_SCAN.update({"status":"running","progress":0,"scanned":0,"matched":0,"failed":0,"uptrend":[],"downtrend":[],"scan_diagnostics":[],"atr5_above_atr20_pass_count":0,"downside_range_expansion_pass_count":0,"both_new_checks_pass_count":0,"errors":[],"message":"Restarting Volume Profile scanner."})
    _VOLUME_PROFILE_TASK=asyncio.create_task(_run_volume_profile_scan())
    return {"status":"running","message":"Volume Profile scan started."}



# Independent rejection scanners. Existing Volume Profile scanner above is intentionally untouched.
from fastapi_backend.vp_rejection_engine import analyze as _analyze_vp_rejections

_DAILY_VP = {"status":"idle","progress":0,"scanned":0,"total":0,"matched":0,"failed":0,"valSupport":[],"vahResistance":[],"errors":[],"message":"Run the Daily VP Scanner manually."}
_INTRADAY_VP = {"status":"idle","progress":0,"scanned":0,"total":0,"matched":0,"failed":0,"valSupport":[],"vahResistance":[],"errors":[],"autoEnabled":False,"message":"Intraday VP Scanner is idle."}
_DAILY_VP_TASK: Optional[asyncio.Task] = None
_INTRADAY_VP_TASK: Optional[asyncio.Task] = None
_INTRADAY_VP_AUTO_TASK: Optional[asyncio.Task] = None
_VP_REJECTION_INTERVAL = max(3.1, float(os.getenv("FYERS_VP_REJECTION_REQUEST_INTERVAL_SECONDS","3.1")))

def _vp_stock_universe() -> List[str]:
    master = _load_fyers_fo_symbol_master("NSE")
    excluded = {"NIFTY","BANKNIFTY","FINNIFTY","MIDCPNIFTY","NIFTYNXT50"}
    found = set()
    pattern = re.compile(r"^([A-Z0-9&-]+?)(?=\d{2}[A-Z]{3})")
    for ticker in master:
        raw = str(ticker).split(":",1)[-1].upper()
        match = pattern.search(raw)
        if match and match.group(1) not in excluded:
            found.add(match.group(1).strip("-"))
    return sorted(x for x in found if x)

async def _run_vp_rejection_scan(kind: str) -> None:
    state = _DAILY_VP if kind=="daily" else _INTRADAY_VP
    timeframe = "D" if kind=="daily" else "30"
    try:
        symbols = await asyncio.to_thread(_vp_stock_universe)
        fyers = get_fyers_client()
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        end_day = now.date()
        start_day = end_day - timedelta(days=420 if kind=="daily" else 120)
        state.update({"total":len(symbols),"scanned":0,"progress":0,"valSupport":[],"vahResistance":[],"errors":[],"message":f"Scanning {len(symbols)} F&O stocks with {timeframe} candles."})
        val=[]; vah=[]; errors=[]
        for i,symbol in enumerate(symbols,1):
            try:
                raw=await asyncio.to_thread(_request_fyers_history,fyers,data={"symbol":f"NSE:{symbol}-EQ","resolution":timeframe,"date_format":"1","range_from":start_day.isoformat(),"range_to":end_day.isoformat(),"cont_flag":"1"})
                if not isinstance(raw,dict) or raw.get("s")!="ok": raise RuntimeError(str(raw.get("message","FYERS history failed")) if isinstance(raw,dict) else "Invalid FYERS history response")
                live = None
                if kind == "intraday":
                    # Pace every FYERS request and fetch this symbol's live quote
                    # immediately after its history response, never from a stale
                    # batch collected at the beginning of a long scan.
                    await asyncio.sleep(_VP_REJECTION_INTERVAL)
                    quote_raw = await asyncio.to_thread(
                        fyers.quotes, data={"symbols": f"NSE:{symbol}-EQ"}
                    )
                    if isinstance(quote_raw, dict) and quote_raw.get("s") == "ok":
                        for item in quote_raw.get("d", []):
                            if str(item.get("n", "")).split(":")[-1] == f"{symbol}-EQ":
                                try:
                                    candidate = float(item.get("v", {}).get("lp"))
                                    if math.isfinite(candidate) and candidate > 0:
                                        live = candidate
                                except (TypeError, ValueError):
                                    pass
                    if live is None:
                        raise RuntimeError("Fresh live FYERS quote unavailable; row excluded without substituting a candle close.")
                a,b=_analyze_vp_rejections(symbol,raw.get("candles",[]),live,timeframe)
                val.extend(a); vah.extend(b)
            except Exception as exc:
                errors.append({"symbol":symbol,"message":str(exc)[:220]})
            state.update({"scanned":i,"progress":round(i/max(1,len(symbols))*100,1),"valSupport":val,"vahResistance":vah,"matched":len(val)+len(vah),"failed":len(errors),"errors":errors[-40:],"message":f"Processed {i}/{len(symbols)} stocks · {len(val)} VAL support · {len(vah)} VAH resistance."})
            if i < len(symbols): await asyncio.sleep(_VP_REJECTION_INTERVAL)
        state.update({"status":"completed","progress":100,"scanned":len(symbols),"matched":len(val)+len(vah),"failed":len(errors),"valSupport":val,"vahResistance":vah,"errors":errors[-40:],"completedAt":datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),"message":f"Completed: {len(val)} VAL support and {len(vah)} VAH resistance matches."})
    except Exception as exc:
        state.update({"status":"failed","message":str(exc)[:500]})

def _vp_payload(state: Dict[str,Any], name: str) -> Dict[str,Any]:
    return {"scanner":name,**state,"requestIntervalSeconds":_VP_REJECTION_INTERVAL}

@app.get("/scanner/daily-vp")
async def get_daily_vp_scanner():
    return _vp_payload(_DAILY_VP,"Daily VP Scanner")

@app.post("/scanner/daily-vp/run")
async def run_daily_vp_scanner():
    global _DAILY_VP_TASK
    if _is_market_open_ist():
        _DAILY_VP.update({"message":"Daily VP Scanner is for offline-market analysis only. No scan was started during NSE market hours."})
        return _vp_payload(_DAILY_VP,"Daily VP Scanner")
    if _DAILY_VP_TASK and not _DAILY_VP_TASK.done():
        return _vp_payload(_DAILY_VP,"Daily VP Scanner")
    _DAILY_VP.update({"status":"running","progress":0,"scanned":0,"matched":0,"failed":0,"valSupport":[],"vahResistance":[],"errors":[],"message":"Starting manual daily scan."})
    _DAILY_VP_TASK=asyncio.create_task(_run_vp_rejection_scan("daily"))
    return _vp_payload(_DAILY_VP,"Daily VP Scanner")

@app.get("/scanner/intraday-vp")
async def get_intraday_vp_scanner():
    return _vp_payload(_INTRADAY_VP,"Intraday VP Scanner")

@app.post("/scanner/intraday-vp/run")
async def run_intraday_vp_scanner():
    global _INTRADAY_VP_TASK
    if not _is_market_open_ist():
        _INTRADAY_VP.update({"message":"Intraday VP Scanner is available only during NSE market hours (09:15–15:30 IST). No scan was started."})
        return _vp_payload(_INTRADAY_VP,"Intraday VP Scanner")
    if _INTRADAY_VP_TASK and not _INTRADAY_VP_TASK.done():
        return _vp_payload(_INTRADAY_VP,"Intraday VP Scanner")
    _INTRADAY_VP.update({"status":"running","progress":0,"scanned":0,"matched":0,"failed":0,"valSupport":[],"vahResistance":[],"errors":[],"message":"Starting manual 30-minute scan."})
    _INTRADAY_VP_TASK=asyncio.create_task(_run_vp_rejection_scan("intraday"))
    return _vp_payload(_INTRADAY_VP,"Intraday VP Scanner")

async def _intraday_vp_auto_loop():
    global _INTRADAY_VP_TASK
    while _INTRADAY_VP.get("autoEnabled"):
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        if _is_market_open_ist() and (not _INTRADAY_VP_TASK or _INTRADAY_VP_TASK.done()):
            _INTRADAY_VP.update({"status":"running","progress":0,"scanned":0,"matched":0,"failed":0,"valSupport":[],"vahResistance":[],"errors":[],"message":"Automatic 30-minute scan started."})
            _INTRADAY_VP_TASK = asyncio.create_task(_run_vp_rejection_scan("intraday"))
        # Align checks to NSE 30-minute clock boundaries; never overlap a scan.
        minutes_to_next = 30 - (now.minute % 30)
        seconds_to_next = minutes_to_next * 60 - now.second
        await asyncio.sleep(max(1, seconds_to_next))

@app.post("/scanner/intraday-vp/auto/start")
async def start_intraday_vp_auto():
    global _INTRADAY_VP_AUTO_TASK
    _INTRADAY_VP["autoEnabled"]=True
    if not _INTRADAY_VP_AUTO_TASK or _INTRADAY_VP_AUTO_TASK.done():
        _INTRADAY_VP_AUTO_TASK=asyncio.create_task(_intraday_vp_auto_loop())
    return _vp_payload(_INTRADAY_VP,"Intraday VP Scanner")

@app.post("/scanner/intraday-vp/auto/stop")
async def stop_intraday_vp_auto():
    _INTRADAY_VP["autoEnabled"]=False
    return _vp_payload(_INTRADAY_VP,"Intraday VP Scanner")


def _map_order_type(order_type: str) -> int:
    return {"LIMIT": 1, "MARKET": 2, "SL": 4, "SL-M": 3}.get(order_type.upper(), 1)


@app.post("/orders")
def place_order(order: OrderPayload):
    fyers = get_fyers_client()
    fyers_symbol = order.symbol if ":" in order.symbol else f"{order.exchange}:{order.symbol}"
    data = {
        "symbol": fyers_symbol,
        "qty": order.qty,
        "type": _map_order_type(order.orderType),
        "side": 1 if order.side == "BUY" else -1,
        "productType": order.product,
        "limitPrice": order.price if order.orderType in ("LIMIT", "SL") else 0,
        "stopPrice": order.triggerPrice if order.orderType in ("SL", "SL-M") else 0,
        "validity": "DAY",
        "disclosedQty": 0,
        "offlineOrder": False,
        "orderTag": (order.tag or APP_NAME)[:20],
    }
    resp = fyers.place_order(data=data)
    if resp.get("s") != "ok":
        raise HTTPException(status_code=400, detail=resp.get("message", "Order rejected by Fyers."))
    return {
        "order_id": resp.get("id", ""),
        "status": "PLACED",
        "message": resp.get("message", "Order submitted to Fyers."),
    }


@app.post("/orders/basket")
def place_basket(payload: BasketPayload):
    ordered = sorted(payload.orders, key=lambda o: 0 if o.side == "BUY" else 1)
    results = [place_order(leg) for leg in ordered]
    return {
        "placed": len(results),
        "orders": results,
        "message": f"Placed {len(results)} legs via {payload.app_name} ({payload.static_ip}).",
    }
