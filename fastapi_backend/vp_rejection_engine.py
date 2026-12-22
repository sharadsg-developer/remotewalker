from __future__ import annotations

from collections import defaultdict
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo
from typing import Any

from fastapi_backend.volume_profile_engine import _frame as _validated_frame, _profile as _validated_profile

IST = ZoneInfo("Asia/Kolkata")


def _dt(ts: Any) -> datetime:
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts, IST)
    return datetime.fromisoformat(str(ts)).astimezone(IST)


def _profile(candles: list) -> dict:
    """Use the established Volume Profile calculation, fed only this scan's bars."""
    frame = _validated_frame(candles)
    return _validated_profile(frame)


def _pattern(prev: list | None, c: list, bullish: bool) -> str | None:
    o,h,l,cl = map(float, (c[1],c[2],c[3],c[4]))
    body = abs(cl-o); span = max(h-l, 1e-9); lower=min(o,cl)-l; upper=h-max(o,cl)
    if bullish:
        if lower >= max(body*2, span*.45) and upper <= span*.2 and cl >= o:
            return "Hammer / bullish pin bar"
        if prev:
            po,pc=float(prev[1]),float(prev[4])
            if pc < po and cl > o and o <= pc and cl >= po: return "Bullish engulfing"
    else:
        if upper >= max(body*2, span*.45) and lower <= span*.2 and cl <= o:
            return "Shooting star / bearish pin bar"
        if prev:
            po,pc=float(prev[1]),float(prev[4])
            if pc > po and cl < o and o >= pc and cl <= po: return "Bearish engulfing"
    return None


def analyze(symbol: str, candles: list, live_price: float | None, timeframe: str, now: datetime | None=None) -> tuple[list, list]:
    now = now or datetime.now(IST)
    bars = [c for c in candles if isinstance(c,(list,tuple)) and len(c)>=6]
    bars.sort(key=lambda c: c[0])
    if timeframe == "D":
        # FYERS daily candle timestamp is session start; only include sessions whose 15:30 close has passed.
        bars = [c for c in bars if _dt(c[0]).date() < now.date() or ( _dt(c[0]).date()==now.date() and now.time() >= datetime.strptime("15:30","%H:%M").time())]
    else:
        # Only fully completed 30-minute bars; candle timestamps mark interval start.
        bars = [c for c in bars if _dt(c[0]) + timedelta(minutes=30) <= now]
    if len(bars) < 8: return [], []
    last = bars[-1]; prev = bars[-2]
    last_dt = _dt(last[0]); current_week = now.date() - timedelta(days=now.weekday())
    month_start = now.date().replace(day=1)
    week_bars = [c for c in bars if (d:=_dt(c[0]).date()) >= current_week-timedelta(days=7) and d < current_week]
    month_bars = [c for c in bars if (d:=_dt(c[0]).date()) >= (month_start.replace(day=1)-timedelta(days=1)).replace(day=1) and d < month_start]
    # If data ends in a completed historical period, levels refer to the immediately preceding completed periods.
    if not week_bars or not month_bars: return [], []
    week = _profile(week_bars); month = _profile(month_bars)
    price = float(last[4]) if timeframe=="D" else live_price
    if price is None or price <= 0: return [], []
    bullish = _pattern(prev,last,True); bearish = _pattern(prev,last,False)
    val_rows=[]; vah_rows=[]
    for level_name, level in (("Previous Week VAL",week["val"]),("Previous Month VAL",month["val"])):
        if level is not None and float(last[3]) <= level <= float(last[2]) and float(last[4]) > level and bullish:
            val_rows.append({"symbol":symbol,"price":round(price,2),"previousWeek":week,"previousMonth":month,"hitAt":last_dt.isoformat(),"pattern":bullish,"level":level_name})
    for level_name, level in (("Previous Week VAH",week["vah"]),("Previous Month VAH",month["vah"])):
        if level is not None and float(last[3]) <= level <= float(last[2]) and float(last[4]) < level and bearish:
            vah_rows.append({"symbol":symbol,"price":round(price,2),"previousWeek":week,"previousMonth":month,"hitAt":last_dt.isoformat(),"pattern":bearish,"level":level_name})
    return val_rows, vah_rows
