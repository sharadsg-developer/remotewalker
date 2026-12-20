"""Estimated volume-at-price scanner built from FYERS 5-minute OHLCV candles."""
from __future__ import annotations
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Any
import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")

def _frame(candles: list) -> pd.DataFrame:
    rows=[]
    for c in candles:
        if not isinstance(c,list) or len(c)<6: continue
        try:
            ts=datetime.fromtimestamp(float(c[0]),timezone.utc).astimezone(IST)
            o,h,l,cl,v=map(float,c[1:6])
            if v>=0 and all(np.isfinite(x) for x in (o,h,l,cl,v)):
                rows.append((ts,o,h,l,cl,v))
        except (ValueError,TypeError,OverflowError): continue
    if not rows: return pd.DataFrame()
    return pd.DataFrame(rows,columns=["dt","open","high","low","close","volume"]).sort_values("dt").drop_duplicates("dt").reset_index(drop=True)

def _profile(df: pd.DataFrame) -> dict:
    if df.empty: return {"poc":None,"vah":None,"val":None}
    lo=float(df.low.min()); hi=float(df.high.max())
    if hi<=lo: return {"poc":round(lo,2),"vah":round(hi,2),"val":round(lo,2)}
    # Distribute each candle's volume uniformly across its high-low price interval.
    bins=max(24,min(120,int(np.sqrt(len(df))*3)))
    edges=np.linspace(lo,hi,bins+1); hist=np.zeros(bins,dtype=float)
    for r in df.itertuples():
        a=max(0,min(bins-1,int(np.searchsorted(edges,r.low,side="right")-1)))
        b=max(0,min(bins-1,int(np.searchsorted(edges,r.high,side="right")-1)))
        if b<a: a,b=b,a
        if b==a: hist[a]+=r.volume
        else:
            width=b-a+1
            hist[a:b+1]+=float(r.volume)/width
    if not hist.sum(): return {"poc":None,"vah":None,"val":None}
    poc=int(np.argmax(hist)); left=right=poc; accumulated=hist[poc]; target=hist.sum()*0.70
    while accumulated<target and (left>0 or right<bins-1):
        lv=hist[left-1] if left>0 else -1
        rv=hist[right+1] if right<bins-1 else -1
        if rv>lv: right+=1; accumulated+=hist[right]
        else: left-=1; accumulated+=hist[left]
    return {"poc":round(float((edges[poc]+edges[poc+1])/2),2),
            "vah":round(float(edges[right+1]),2),"val":round(float(edges[left]),2)}

def _atr(df: pd.DataFrame,n:int)->pd.Series:
    prev=df.close.shift(1)
    tr=pd.concat([(df.high-df.low),(df.high-prev).abs(),(df.low-prev).abs()],axis=1).max(axis=1)
    return tr.ewm(alpha=1/n,adjust=False,min_periods=n).mean()

def _supertrend(d: pd.DataFrame,n=14,m=3.0)->bool|None:
    if len(d)<n+3:return None
    atr=_atr(d,n); mid=(d.high+d.low)/2
    upper=mid+m*atr; lower=mid-m*atr
    final_u=upper.copy(); final_l=lower.copy()
    for i in range(1,len(d)):
        final_u.iloc[i]=upper.iloc[i] if upper.iloc[i]<final_u.iloc[i-1] or d.close.iloc[i-1]>final_u.iloc[i-1] else final_u.iloc[i-1]
        final_l.iloc[i]=lower.iloc[i] if lower.iloc[i]>final_l.iloc[i-1] or d.close.iloc[i-1]<final_l.iloc[i-1] else final_l.iloc[i-1]
    trend=True
    for i in range(1,len(d)):
        if trend and d.close.iloc[i]<final_l.iloc[i]: trend=False
        elif not trend and d.close.iloc[i]>final_u.iloc[i]: trend=True
    return trend

def calculate_volume_profile_row(symbol: str,candles:list,quote_ltp:float|None=None,market_open:bool=False,timeframe:str="5")->dict|None:
    df=_frame(candles)
    if df.empty:return None
    if timeframe=="D":
        bars=df.copy()
    else:
        bars=df.copy()
    if len(bars)<55:return None
    dates=sorted(bars.dt.dt.date.unique())
    if len(dates)<3:return None
    current_day=dates[-1]
    prev=bars[bars.dt.dt.date<current_day]
    prev_day=max(prev.dt.dt.date)
    pd_df=prev[prev.dt.dt.date==prev_day]
    week_start=current_day-pd.Timedelta(days=current_day.weekday())
    week=bars[bars.dt.dt.date<week_start]
    if week.empty:return None
    week_end=max(week.dt.dt.date); week_start_prev=week_end-pd.Timedelta(days=week_end.weekday())
    pw_df=week[week.dt.dt.date>=week_start_prev]
    month_start=current_day.replace(day=1)
    month=bars[bars.dt.dt.date<month_start]
    if month.empty:return None
    month_key=max((x.year,x.month) for x in month.dt.dt.date)
    pm_df=month[month.dt.dt.date.map(lambda x:(x.year,x.month)==month_key)]
    pday,pweek,pmonth=map(_profile,(pd_df,pw_df,pm_df))
    if any(p["vah"] is None or p["val"] is None for p in (pday,pweek,pmonth)):return None
    a5=_atr(bars,5); a20=_atr(bars,20)
    if pd.isna(a5.iloc[-1]) or pd.isna(a20.iloc[-1]):return None
    cross=bool(len(bars)>1 and a5.iloc[-2]<=a20.iloc[-2] and a5.iloc[-1]>a20.iloc[-1])
    atr_ok=bool(cross or (len(bars)>3 and a5.iloc[-1]>a20.iloc[-1] and a5.iloc[-1]>a5.iloc[-2]))
    ema20=bars.close.ewm(span=20,adjust=False,min_periods=20).mean().iloc[-1]
    ema50=bars.close.ewm(span=50,adjust=False,min_periods=50).mean().iloc[-1]
    st=_supertrend(bars)
    if st is None or pd.isna(ema20) or pd.isna(ema50):return None
    price=float(quote_ltp if market_open and quote_ltp and quote_ltp>0 else bars.close.iloc[-1])
    narrow_width=pday["vah"]-pday["val"]
    larger=next((name for name,p in (("Previous Week",pweek),("Previous Month",pmonth)) if p["val"]<=price<=p["vah"] and (p["vah"]-p["val"])>narrow_width),None)
    buy=bool(st and ema20>ema50 and atr_ok and price>pday["vah"] and larger)

    # Keep the upside rules strict. Downside has a separate, explicitly labelled
    # relaxed path: require a VAL breakdown or a very close approach, plus at
    # least two of three bearish confirmations (Supertrend, EMA20/50, ATR).
    bearish_checks = {
        "Supertrend bearish": not st,
        "EMA20 below EMA50": ema20 < ema50,
        "ATR5 expansion": atr_ok,
    }
    bearish_passed = [name for name, passed in bearish_checks.items() if passed]
    val_buffer = max(float(a5.iloc[-1]) * 0.25, 0.01)
    val_breakdown = price < pday["val"]
    val_near_break = price <= pday["val"] + val_buffer
    sell_strict = bool((not st) and ema20 < ema50 and atr_ok and val_breakdown and larger)
    sell_relaxed = bool(not buy and val_near_break and len(bearish_passed) >= 2)
    sell = sell_strict or sell_relaxed
    if not (buy or sell):return None

    relaxed_conditions = []
    if sell_relaxed and not sell_strict:
        if not val_breakdown:
            relaxed_conditions.append("Strict close below Previous Day VAL relaxed: price is within 0.25 ATR5 above VAL (near-breakdown only).")
        if not larger:
            relaxed_conditions.append("Previous Week/Month profile containment filter relaxed.")
        for name, passed in bearish_checks.items():
            if not passed:
                relaxed_conditions.append(f"{name} confirmation relaxed; the other two bearish confirmations passed.")
    reasoning = (
        "STRICT: all original downside conditions passed."
        if sell_strict else
        "RELAXED DOWNSIDE CANDIDATE. " + " ".join(relaxed_conditions) +
        " Bearish confirmations passed: " + ", ".join(bearish_passed) + "."
        if sell else
        "STRICT: all original upside conditions passed."
    )
    today=bars[bars.dt.dt.date==current_day]
    vwap=float((today.close*today.volume).sum()/today.volume.sum()) if timeframe!="D" and today.volume.sum()>0 else None
    hour_delta=round(price-float(bars.close.iloc[-13]),2) if timeframe!="D" and len(bars)>=13 else None
    recent=float(bars.volume.tail(12).sum()); prior=float(bars.volume.iloc[-24:-12].sum())
    vdelta=round((recent-prior)/prior*100,2) if prior>0 and timeframe!="D" else None
    mid=bars.close.rolling(20).mean(); sd=bars.close.rolling(20).std(ddof=0)
    width=4*2*sd/mid.replace(0,np.nan)
    pct=width.rolling(100).apply(lambda x:100*np.count_nonzero(x<=x[-1])/len(x),raw=True).rolling(7).mean()
    bbwp=float(pct.iloc[-1]) if pd.notna(pct.iloc[-1]) else None
    e12=bars.volume.ewm(span=12,adjust=False).mean(); e26=bars.volume.ewm(span=26,adjust=False).mean()
    pvo=float(((e12-e26)/e26.replace(0,np.nan)*100).iloc[-1])
    return {"symbol":symbol,"signal":"BUY" if buy else "SELL","trend":"UPTREND" if buy else "DOWNTREND",
      "price":round(price,2),"hourDelta":hour_delta,"previousDay":pday,"previousWeek":pweek,"previousMonth":pmonth,
      "breaksThrough":(f"{larger} VP range after Previous Day VAH breakout" if buy else (f"Previous Day VAL breakdown; {larger} VP range" if sell_strict else ("Previous Day VAL near-break" if not val_breakdown else "Previous Day VAL breakdown") + ("; outside Previous Week/Month VP range" if not larger else "; inside Previous Week/Month VP range"))),
      "sessionVwap":round(vwap,2) if vwap is not None else None,"supertrend":"GREEN" if st else "RED",
      "ema20":round(float(ema20),2),"ema50":round(float(ema50),2),"timeframe":"Daily" if timeframe=="D" else "30-minute" if timeframe=="30" else "5-minute",
      "volumeDelta1hPct":vdelta,"atr5":round(float(a5.iloc[-1]),3),"atr20":round(float(a20.iloc[-1]),3),
      "bbwp":round(bbwp,2) if bbwp is not None else None,
      "bbwpStatus":"Contraction" if bbwp is not None and bbwp<15 else "Expansion" if bbwp is not None else "N/A",
      "pvoPct":round(pvo,2) if np.isfinite(pvo) else None,
      "qualification":"relaxed" if sell and not sell_strict else "strict",
      "relaxedConditions":relaxed_conditions if sell else [],
      "reasoning":reasoning}
