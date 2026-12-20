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
    if len(df)<60:return None
    now=df.dt.iloc[-1].date()
    today=df[df.dt.dt.date==now]
    prev=df[df.dt.dt.date<now]
    if today.empty or prev.empty:return None
    prev_day=prev.dt.dt.date.max()
    pd_df=prev[prev.dt.dt.date==prev_day]
    # Use completed calendar week/month only; exclude current week/month.
    week_start=now-pd.Timedelta(days=now.weekday())
    week=prev[prev.dt.dt.date<week_start]
    if week.empty: return None
    prev_week_end=week.dt.dt.date.max()
    prev_week_start=prev_week_end-pd.Timedelta(days=prev_week_end.weekday())
    pw_df=week[week.dt.dt.date>=prev_week_start]
    month_start=now.replace(day=1)
    month=prev[prev.dt.dt.date<month_start]
    if month.empty:return None
    pm_key=max((x.year,x.month) for x in month.dt.dt.date)
    pm_df=month[month.dt.dt.date.map(lambda x:(x.year,x.month)==pm_key)]
    pday,pweek,pmonth=map(_profile,(pd_df,pw_df,pm_df))
    # Completed daily bars from available 5-minute candles.
    daily=df.set_index("dt").resample("1D").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    daily=daily[daily.index.dayofweek<5]
    st=_supertrend(daily)
    # Intraday ATR and volume indicators.
    a5=_atr(df,5); a20=_atr(df,20)
    atr5=float(a5.iloc[-1]); atr20=float(a20.iloc[-1])
    cross=bool(len(a5)>1 and a5.iloc[-2]<=a20.iloc[-2] and atr5>atr20)
    atr_up=bool(len(a5)>3 and a5.iloc[-1]>a5.iloc[-2]>a5.iloc[-3])
    # Volume delta = latest 12 bars vs preceding 12 bars, percentage.
    vnow=float(bars.volume.tail(12).sum()); vold=float(bars.volume.iloc[-24:-12].sum())
    vdelta=((vnow-vold)/vold*100) if vold>0 else None
    last=df.iloc[-1]; price=float(quote_ltp if market_open and quote_ltp and quote_ltp>0 else last.close)
    vwap=float((today.close*today.volume).sum()/today.volume.sum()) if today.volume.sum()>0 else None
    ema50=float(daily.close.ewm(span=50,adjust=False,min_periods=50).mean().iloc[-1]) if len(daily)>=50 else None
    # Three consecutive rising volume bars and directional closes.
    tail=df.tail(3)
    rising_vol=bool(len(tail)==3 and tail.volume.iloc[0]<tail.volume.iloc[1]<tail.volume.iloc[2])
    buying=bool(rising_vol and (tail.close.diff().dropna()>0).all())
    selling=bool(rising_vol and (tail.close.diff().dropna()<0).all())
    # BBWP(7,100,2): 20-bar BB width percentile over 100 widths, SMA 7.
    mid=df.close.rolling(20).mean(); sd=df.close.rolling(20).std(ddof=0)
    width=(4*2.0*sd/mid.replace(0,np.nan))*100
    raw=width.rolling(100).apply(lambda x:100*np.count_nonzero(x<=x[-1])/len(x),raw=True)
    bbwp=float(raw.rolling(7).mean().iloc[-1]) if len(raw)>=106 and pd.notna(raw.rolling(7).mean().iloc[-1]) else None
    zone=("Contraction" if bbwp<15 else "Early Expansion" if bbwp<=35 else "Expansion" if bbwp<=75 else "Extended") if bbwp is not None else "N/A"
    # PVO(12,26,9), percent.
    ve12=df.volume.ewm(span=12,adjust=False).mean(); ve26=df.volume.ewm(span=26,adjust=False).mean()
    pvo=float(((ve12-ve26)/ve26.replace(0,np.nan)*100).iloc[-1])
    bullish=bool(st is True and buying and pday["poc"] is not None and price>pday["poc"] and vwap is not None and ema50 is not None and price>vwap and price>ema50 and price>pday["vah"] and ((pweek["val"]<=price<=pweek["vah"]) or (pmonth["val"]<=price<=pmonth["vah"])) and cross and atr_up)
    bearish=bool(st is False and selling and pday["poc"] is not None and price<pday["poc"] and vwap is not None and ema50 is not None and price<vwap and price<ema50 and price<pday["val"] and ((pweek["val"]<=price<=pweek["vah"]) or (pmonth["val"]<=price<=pmonth["vah"])) and cross and atr_up)
    if not bullish and not bearish:return None
    breaks=["Previous Day VAH/VAL breakout into "+str(larger)+" VP range"]
    if bullish:
        if price>pweek["vah"]:breaks.append("Previous Week VAH")
        if price>pmonth["vah"]:breaks.append("Previous Month VAH")
    else:
        if price<pweek["val"]:breaks.append("Previous Week VAL")
        if price<pmonth["val"]:breaks.append("Previous Month VAL")
    return {"symbol":symbol,"signal":"BUY" if bullish else "SELL","trend":"UPTREND" if bullish else "DOWNTREND",
      "price":round(price,2),"hourDelta":round(price-float(df.close.iloc[-13]),2) if len(df)>=13 else None,
      "previousDay":pday,"previousWeek":pweek,"previousMonth":pmonth,"breaksThrough":", ".join(breaks),
      "sessionVwap":round(vwap,2) if vwap is not None else None,"supertrend":"GREEN" if st else "RED","ema20":round(float(ema20),2),"ema50":round(float(ema50),2),"timeframe":"Daily" if timeframe=="D" else "5-minute",
      "volumeDelta1hPct":round(vdelta,2) if vdelta is not None else None,"atr5":round(atr5,3),"atr20":round(atr20,3),
      "bbwp":round(bbwp,2) if bbwp is not None else None,"bbwpStatus":zone,"pvoPct":round(pvo,2) if np.isfinite(pvo) else None}
