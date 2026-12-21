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


def calculate_volume_profile_diagnostics(symbol: str,candles:list,quote_ltp:float|None=None,market_open:bool=False,timeframe:str="5")->dict:
    """Return per-symbol bearish-condition diagnostics, including non-matching stocks."""
    result={"symbol":symbol,"priceBelowPreviousDayVAL":"FAIL","bearishSupertrend":"FAIL","ema20BelowEma50":"FAIL","atrDataAvailable":"NO","atr5AboveAtr20":"FAIL","volumeProfilesAvailable":"NO","downsideRangeExpansion":"FAIL","rangeExpansionProfiles":[]}
    df=_frame(candles)
    if df.empty:return result
    bars=df.copy()
    if len(bars)<55:return result
    dates=sorted(bars.dt.dt.date.unique())
    if len(dates)<3:return result
    current_day=dates[-1]
    prev=bars[bars.dt.dt.date<current_day]
    if prev.empty:return result
    prev_day=max(prev.dt.dt.date)
    pd_df=prev[prev.dt.dt.date==prev_day]
    week_start=current_day-pd.Timedelta(days=current_day.weekday())
    week=bars[bars.dt.dt.date<week_start]
    month_start=current_day.replace(day=1)
    month=bars[bars.dt.dt.date<month_start]
    pw_df=week[week.dt.dt.date>=max(week.dt.dt.date)-pd.Timedelta(days=max(week.dt.dt.date).weekday())] if not week.empty else week
    if not month.empty:
        month_key=max((x.year,x.month) for x in month.dt.dt.date)
        pm_df=month[month.dt.dt.date.map(lambda x:(x.year,x.month)==month_key)]
    else: pm_df=month
    pday,pweek,pmonth=map(_profile,(pd_df,pw_df,pm_df))
    day_ok=pday["vah"] is not None and pday["val"] is not None
    all_profiles_ok=all(p["vah"] is not None and p["val"] is not None for p in (pday,pweek,pmonth))
    result["volumeProfilesAvailable"]="YES" if all_profiles_ok else "NO"
    if day_ok:
        price=float(quote_ltp if market_open and quote_ltp and quote_ltp>0 else bars.close.iloc[-1])
        result["priceBelowPreviousDayVAL"]="PASS" if price<pday["val"] else "FAIL"
    a5=_atr(bars,5); a20=_atr(bars,20)
    atr_ok_data=not pd.isna(a5.iloc[-1]) and not pd.isna(a20.iloc[-1])
    result["atrDataAvailable"]="YES" if atr_ok_data else "NO"
    if atr_ok_data:
        result["atr5AboveAtr20"]="PASS" if float(a5.iloc[-1])>float(a20.iloc[-1]) else "FAIL"
    # A downside range expansion passes when the latest candle's low extends
    # below the VAL of any available previous-day, previous-week, or previous-month profile.
    latest_candle_low=float(bars.low.iloc[-1])
    breached_profiles=[
        name for name,profile in (("Previous Day",pday),("Previous Week",pweek),("Previous Month",pmonth))
        if profile["val"] is not None and latest_candle_low<float(profile["val"])
    ]
    result["rangeExpansionProfiles"]=breached_profiles
    result["downsideRangeExpansion"]="PASS" if breached_profiles else "FAIL"
    result["latestCandleLow"]=round(latest_candle_low,2)
    result["profileVALs"]={name:profile["val"] for name,profile in (("Previous Day",pday),("Previous Week",pweek),("Previous Month",pmonth))}
    ema20=bars.close.ewm(span=20,adjust=False,min_periods=20).mean().iloc[-1]
    ema50=bars.close.ewm(span=50,adjust=False,min_periods=50).mean().iloc[-1]
    if pd.notna(ema20) and pd.notna(ema50):
        result["ema20BelowEma50"]="PASS" if ema20<ema50 else "FAIL"
    st=_supertrend(bars)
    if st is not None: result["bearishSupertrend"]="PASS" if not st else "FAIL"
    return result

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
    # Previous-day profile is required for the strict upside breakout.
    # Weekly/monthly profiles are optional so they cannot block downside candidates.
    if pday["vah"] is None or pday["val"] is None:return None
    a5=_atr(bars,5); a20=_atr(bars,20)
    atr_data_available=bool(pd.notna(a5.iloc[-1]) and pd.notna(a20.iloc[-1]))
    cross=bool(atr_data_available and len(bars)>1 and pd.notna(a5.iloc[-2]) and pd.notna(a20.iloc[-2]) and a5.iloc[-2]<=a20.iloc[-2] and a5.iloc[-1]>a20.iloc[-1])
    atr_ok=bool(atr_data_available and (cross or (len(bars)>3 and pd.notna(a5.iloc[-2]) and a5.iloc[-1]>a20.iloc[-1] and a5.iloc[-1]>a5.iloc[-2])))
    ema20=bars.close.ewm(span=20,adjust=False,min_periods=20).mean().iloc[-1]
    ema50=bars.close.ewm(span=50,adjust=False,min_periods=50).mean().iloc[-1]
    st=_supertrend(bars)
    if pd.isna(ema20) or pd.isna(ema50):return None
    price=float(quote_ltp if market_open and quote_ltp and quote_ltp>0 else bars.close.iloc[-1])
    narrow_width=pday["vah"]-pday["val"]
    larger=next((name for name,p in (("Previous Week",pweek),("Previous Month",pmonth)) if p["vah"] is not None and p["val"] is not None and p["val"]<=price<=p["vah"] and (p["vah"]-p["val"])>narrow_width),None)
    buy=bool(st and ema20>ema50 and atr_ok and price>pday["vah"] and larger)

    # Upside qualification remains unchanged. Downside requires Previous Day
    # VAL breakdown, bearish EMA alignment, and latest-candle low below at
    # least one available previous-day/week/month profile VAL.
    bearish_ema = ema20 < ema50
    below_previous_day_val = price < pday["val"]
    latest_low = float(bars.low.iloc[-1])
    downside_range_expansion = any(
        profile["val"] is not None and latest_low < float(profile["val"])
        for profile in (pday, pweek, pmonth)
    )
    # Daily scans retain the full-session volume comparison. Intraday 30-minute
    # scans compare cumulative volume through the latest available 30-minute
    # candle timestamp with the same time-of-day cutoff in the prior 20 sessions.
    daily_volume = bars.groupby(bars.dt.dt.date).volume.sum()
    historical_daily_volumes = daily_volume[daily_volume.index < current_day].tail(20)
    current_day_volume = float(daily_volume.loc[current_day])
    average_volume_20d = (
        float(historical_daily_volumes.mean()) if len(historical_daily_volumes) == 20 else None
    )
    volume_comparison_time = None
    volume_history_values = []
    if timeframe == "D":
        volume_comparison_value = current_day_volume
        volume_comparison_average = average_volume_20d
        volume_comparison_label = "full-day volume"
    else:
        current_session = bars[bars.dt.dt.date == current_day].copy()
        # FYERS 30-minute candle timestamps are the available time buckets.
        # Use the latest returned bucket (nearest available scan-time bucket),
        # so current and historical cumulative volumes end at the same time.
        cutoff_time = current_session.dt.iloc[-1].time()
        volume_comparison_time = cutoff_time.strftime("%H:%M")
        current_day_intraday = float(
            current_session.loc[current_session.dt.dt.time <= cutoff_time, "volume"].sum()
        )
        prior_dates = sorted(d for d in bars.dt.dt.date.unique() if d < current_day)[-20:]
        for session_date in prior_dates:
            session = bars[bars.dt.dt.date == session_date]
            session_volume = float(
                session.loc[session.dt.dt.time <= cutoff_time, "volume"].sum()
            )
            volume_history_values.append(session_volume)
        volume_comparison_value = current_day_intraday
        volume_comparison_average = (
            float(np.mean(volume_history_values)) if len(volume_history_values) == 20 else None
        )
    volume_above_20d_average = bool(
        volume_comparison_average is not None
        and volume_comparison_value > volume_comparison_average
    )
    sell = bool(
        not buy and below_previous_day_val and bearish_ema
        and downside_range_expansion and volume_above_20d_average
    )
    if not (buy or sell):return None

    relaxed_conditions = [
        "Supertrend direction is not a downside qualification gate.",
        "ATR expansion is a supporting diagnostic, not a mandatory downside gate.",
        ("Volume is required: current-day full-session volume must exceed the previous 20-session daily average."
         if timeframe == "D" else
         f"Volume is required: cumulative volume through {volume_comparison_time} must exceed the same-time average of the previous 20 sessions."),
        "Weekly/monthly profile containment is not required; latest candle low must break at least one available profile VAL.",
    ] if sell else []
    reasoning = (
        "DOWNSIDE: Previous Day VAL breakdown, EMA20 below EMA50, and latest-candle downside range expansion passed. "
        f"ATR expansion diagnostic: {'PASS' if atr_ok else 'FAIL/NOT CONFIRMED'}; "
        f"Supertrend diagnostic: {'RED' if st is False else 'GREEN' if st is True else 'N/A'}; "
        + (f"Current-day volume: {current_day_volume:.0f}; previous-20-session average: {average_volume_20d:.0f} (PASS)."
           if timeframe == "D" else
           f"Cumulative volume through {volume_comparison_time}: {volume_comparison_value:.0f}; same-time 20-session average: {volume_comparison_average:.0f} (PASS).")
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
    return {"symbol":symbol,"signal":"BUY" if buy else "SELL","trend":"UPTREND" if buy else "DOWNTREND","direction":"Uptrend" if buy else "Downtrend",
      "price":round(price,2),"hourDelta":hour_delta,"previousDay":pday,"previousWeek":pweek,"previousMonth":pmonth,
      "breaksThrough":(f"{larger} VP range after Previous Day VAH breakout" if buy else "Previous Day VAL breakdown; weekly/monthly range filter not applied"),
      "sessionVwap":round(vwap,2) if vwap is not None else None,"supertrend":"GREEN" if st is True else "RED" if st is False else "N/A",
      "ema20":round(float(ema20),2),"ema50":round(float(ema50),2),"timeframe":"Daily" if timeframe=="D" else "30-minute" if timeframe=="30" else "5-minute",
      "volumeDelta1hPct":vdelta,"currentDayVolumeAbove20DayAverage":"PASS" if volume_above_20d_average else "FAIL","currentDayVolume":round(volume_comparison_value,2),"averageDailyVolume20Sessions":round(volume_comparison_average,2) if volume_comparison_average is not None else None,"volumeHistorySessions":len(historical_daily_volumes) if timeframe == "D" else len(volume_history_values),"volumeComparisonTime":volume_comparison_time,"volumeComparisonMethod":"full-day" if timeframe == "D" else "same-time cumulative","atr5":round(float(a5.iloc[-1]),3) if pd.notna(a5.iloc[-1]) else None,"atr20":round(float(a20.iloc[-1]),3) if pd.notna(a20.iloc[-1]) else None,
      "bbwp":round(bbwp,2) if bbwp is not None else None,
      "bbwpStatus":"Contraction" if bbwp is not None and bbwp<15 else "Expansion" if bbwp is not None else "N/A",
      "pvoPct":round(pvo,2) if np.isfinite(pvo) else None,
      "qualification":"relaxed" if sell else "strict",
      "relaxedConditions":relaxed_conditions if sell else [],
      "reasoning":reasoning}
