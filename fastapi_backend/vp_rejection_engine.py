from __future__ import annotations

from collections import defaultdict
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo
from typing import Any

IST = ZoneInfo("Asia/Kolkata")


def _dt(ts: Any) -> datetime:
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts, IST)
    return datetime.fromisoformat(str(ts)).astimezone(IST)


def _profile(candles: list) -> dict:
    bars = [c for c in candles if isinstance(c, (list, tuple)) and len(c) >= 6]
    if not bars:
        return {"poc": None, "vah": None, "val": None}
    lo = min(float(c[3]) for c in bars); hi = max(float(c[2]) for c in bars)
    if hi <= lo:
        return {"poc": round(lo, 2), "vah": round(hi, 2), "val": round(lo, 2)}
    n = max(24, min(120, int(len(bars) ** 0.5 * 3)))
    step = (hi - lo) / n
    hist = [0.0] * n
    for c in bars:
        low, high, vol = float(c[3]), float(c[2]), max(0.0, float(c[5]))
        a = max(0, min(n-1, int((low-lo)/step)))
        b = max(0, min(n-1, int((high-lo)/step)))
        width = max(1, b-a+1)
        for i in range(a, b+1): hist[i] += vol / width
    poc_i = max(range(n), key=lambda i: hist[i])
    target = sum(hist) * .70; left = right = poc_i; covered = hist[poc_i]
    while covered < target and (left > 0 or right < n-1):
        lv = hist[left-1] if left > 0 else -1
        rv = hist[right+1] if right < n-1 else -1
        if rv > lv and right < n-1: right += 1; covered += hist[right]
        elif left > 0: left -= 1; covered += hist[left]
        else: break
    return {"poc": round(lo+(poc_i+.5)*step,2), "vah": round(lo+(right+1)*step,2), "val": round(lo+left*step,2)}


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
    last_dt = _dt(last[0]); current_week = last_dt.date() - timedelta(days=last_dt.weekday())
    month_start = last_dt.date().replace(day=1)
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
