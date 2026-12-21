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

def calculate_volume_profile_row(symbol: str, candles: list, quote_ltp: float | None = None,
                                market_open: bool = False, timeframe: str = "5",
                                filters: dict | None = None, rsi_candles: list | None = None,
                                profile_candles: list | None = None) -> dict | None:
    """Return a row only when every selected filter for its direction passes."""
    bars = _frame(candles)
    if bars.empty:
        return None
    # During a live session, exclude the still-forming 30-minute candle.
    if market_open and timeframe == "30" and len(bars):
        if bars.dt.iloc[-1] + pd.Timedelta(minutes=30) > datetime.now(IST):
            bars = bars.iloc[:-1].reset_index(drop=True)
        # Do not reuse yesterday's final bar as today's "current" bar before
        # the first 30-minute candle has completed.
        if bars.empty or bars.dt.iloc[-1].date() != datetime.now(IST).date():
            return None
    if len(bars) < 2:
        return None

    selected = filters or {}
    up_keys = {k for k, v in (selected.get("uptrend") or {}).items() if v is True}
    down_keys = {k for k, v in (selected.get("downtrend") or {}).items() if v is True}
    if not up_keys and not down_keys:
        return None

    # Build all three volume profiles from dedicated 5-minute FYERS candles.
    # Screening indicators continue to use the selected daily/30-minute bars.
    profile_bars = _frame(profile_candles) if profile_candles is not None else bars.copy()
    if profile_bars.empty:
        return None
    profile_dates = sorted(profile_bars.dt.dt.date.unique())
    profile_current_day = profile_dates[-1]
    profile_prior = profile_bars[profile_bars.dt.dt.date < profile_current_day]
    prev_day = max(profile_prior.dt.dt.date) if not profile_prior.empty else None
    pd_df = profile_prior[profile_prior.dt.dt.date == prev_day] if prev_day is not None else profile_bars.iloc[0:0]
    week_start = profile_current_day - pd.Timedelta(days=profile_current_day.weekday())
    week = profile_bars[profile_bars.dt.dt.date < week_start]
    if week.empty:
        pw_df = week
    else:
        week_end = max(week.dt.dt.date)
        pw_df = week[week.dt.dt.date >= week_end - pd.Timedelta(days=week_end.weekday())]
    month = profile_bars[profile_bars.dt.dt.date < profile_current_day.replace(day=1)]
    if month.empty:
        pm_df = month
    else:
        month_key = max((x.year, x.month) for x in month.dt.dt.date)
        pm_df = month[month.dt.dt.date.map(lambda x: (x.year, x.month) == month_key)]
    pday, pweek, pmonth = map(_profile, (pd_df, pw_df, pm_df))
    current_day = dates[-1]
    day_ok = pday["vah"] is not None and pday["val"] is not None
    week_ok = pweek["vah"] is not None and pweek["val"] is not None
    month_ok = pmonth["vah"] is not None and pmonth["val"] is not None

    # Record the exact completed sessions used to build each profile. These
    # dates make TradingView comparisons auditable, including weekends/holidays.
    previous_day_profile_date = prev_day.isoformat() if prev_day is not None else None
    previous_week_profile_start = min(pw_df.dt.dt.date).isoformat() if not pw_df.empty else None
    previous_week_profile_end = max(pw_df.dt.dt.date).isoformat() if not pw_df.empty else None
    previous_month_profile_start = min(pm_df.dt.dt.date).isoformat() if not pm_df.empty else None
    previous_month_profile_end = max(pm_df.dt.dt.date).isoformat() if not pm_df.empty else None
    reference_session_date = current_day.isoformat()

    # Off-market price is the close of the latest completed FYERS daily candle.
    # Live price is the current FYERS quote; profiles use completed historical sessions.
    price = float(quote_ltp if market_open and quote_ltp is not None and quote_ltp > 0 else bars.close.iloc[-1])
    previous_close = float(bars.close.iloc[-2])
    prev_day_up = bool(day_ok and previous_close <= pday["vah"] and price > pday["vah"])
    prev_day_down = bool(day_ok and previous_close >= pday["val"] and price < pday["val"])
    all_vahs = bool(day_ok and week_ok and month_ok and previous_close <= min(pday["vah"],pweek["vah"],pmonth["vah"]) and price > max(pday["vah"],pweek["vah"],pmonth["vah"]))
    all_vals = bool(day_ok and week_ok and month_ok and previous_close >= max(pday["val"],pweek["val"],pmonth["val"]) and price < min(pday["val"],pweek["val"],pmonth["val"]))

    a5, a20 = _atr(bars,5), _atr(bars,20)
    atr_pass = bool(pd.notna(a5.iloc[-1]) and pd.notna(a20.iloc[-1]) and pd.notna(a5.iloc[-2]) and a5.iloc[-1] > a20.iloc[-1] and a5.iloc[-1] > a5.iloc[-2])
    candle_range_pass = bool((bars.high.iloc[-1]-bars.low.iloc[-1]) > (bars.high.iloc[-2]-bars.low.iloc[-2]))
    wider_month = bool(month_ok and day_ok and (pmonth["vah"]-pmonth["val"]) > (pday["vah"]-pday["val"]))
    value_area_up = bool(wider_month and previous_close <= pday["vah"] and price > pday["vah"] and pmonth["val"] <= price <= pmonth["vah"])
    value_area_down = bool(wider_month and previous_close >= pday["val"] and price < pday["val"] and pmonth["val"] <= price <= pmonth["vah"])

    # RSI is always calculated from 30-minute candles, including off-market scans.
    intraday_frame = _frame(rsi_candles) if rsi_candles else (bars if timeframe == "30" else pd.DataFrame())
    rsi_frame = intraday_frame
    rsi_up = rsi_down = False
    rsi_change = None
    if len(rsi_frame) >= 17:
        close = rsi_frame.close
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
        rsi = 100 - 100/(1 + gain/loss.replace(0,np.nan))
        if pd.notna(rsi.iloc[-1]) and pd.notna(rsi.iloc[-2]) and float(rsi.iloc[-2]) != 0:
            rsi_change = (float(rsi.iloc[-1])-float(rsi.iloc[-2]))/abs(float(rsi.iloc[-2]))*100
            rsi_up, rsi_down = rsi_change > 0.5, rsi_change > -0.5

    st = _supertrend(bars,14,3.0)
    fast_n, slow_n = (20,50) if timeframe == "D" else (9,21)
    ema_fast = bars.close.ewm(span=fast_n,adjust=False,min_periods=fast_n).mean().iloc[-1]
    ema_slow = bars.close.ewm(span=slow_n,adjust=False,min_periods=slow_n).mean().iloc[-1]
    ema_up = bool(pd.notna(ema_fast) and pd.notna(ema_slow) and ema_fast > ema_slow)
    ema_down = bool(pd.notna(ema_fast) and pd.notna(ema_slow) and ema_fast < ema_slow)

    volume_pass = False
    volume_time = None
    volume_value = volume_average = None
    if timeframe == "D":
        daily = bars.groupby(bars.dt.dt.date).volume.sum()
        history = daily[daily.index < current_day].tail(20)
        if current_day in daily.index and len(history) == 20:
            volume_value, volume_average = float(daily.loc[current_day]), float(history.mean())
            volume_pass = volume_value > volume_average
    else:
        session = bars[bars.dt.dt.date == current_day]
        if not session.empty:
            latest = session.iloc[-1]
            bucket_time = latest.dt.time()
            volume_time = bucket_time.strftime("%H:%M")
            volume_value = float(latest.volume)
            history_values = []
            for d in sorted(x for x in bars.dt.dt.date.unique() if x < current_day)[-20:]:
                same_bucket = bars[(bars.dt.dt.date == d) & (bars.dt.dt.time == bucket_time)]
                if not same_bucket.empty:
                    history_values.append(float(same_bucket.volume.iloc[-1]))
            if len(history_values) == 20:
                volume_average = float(np.mean(history_values))
                volume_pass = volume_value > volume_average

    vwap = None
    vwap_source = intraday_frame if timeframe == "D" else bars
    if not vwap_source.empty:
        vwap_day = max(vwap_source.dt.dt.date)
        session = vwap_source[vwap_source.dt.dt.date == vwap_day]
        if not session.empty and session.volume.sum() > 0:
            typical = (session.high + session.low + session.close) / 3
            vwap = float((typical * session.volume).sum() / session.volume.sum())

    up_eval = {
        "previous_day_vah": prev_day_up, "all_three_vahs": all_vahs,
        "atr_expansion": atr_pass, "candle_range_expansion": candle_range_pass,
        "value_area_range_expansion": value_area_up, "rsi_momentum": rsi_up,
        "supertrend": st is True, "volume": volume_pass,
        "session_vwap": vwap is not None and price > vwap, "ema_trend": ema_up,
    }
    down_eval = {
        "previous_day_val": prev_day_down, "all_three_vals": all_vals,
        "atr_expansion": atr_pass, "candle_range_expansion": candle_range_pass,
        "value_area_range_expansion": value_area_down, "rsi_momentum": rsi_down,
        "supertrend": st is False, "volume": volume_pass,
        "session_vwap": vwap is not None and price < vwap, "ema_trend": ema_down,
    }
    up_pass = bool(up_keys) and all(up_eval.get(k,False) for k in up_keys)
    down_pass = bool(down_keys) and all(down_eval.get(k,False) for k in down_keys)
    if up_pass == down_pass:
        return None

    daily = bars.groupby(bars.dt.dt.date).volume.sum()
    daily_history = daily[daily.index < current_day].tail(20)
    avg_daily = float(daily_history.mean()) if len(daily_history)==20 else None
    recent = float(bars.volume.tail(2).sum())
    earlier = float(bars.volume.iloc[-4:-2].sum()) if len(bars)>=4 else 0.0
    vdelta = round((recent-earlier)/earlier*100,2) if earlier>0 and timeframe!="D" else None
    mid, sd = bars.close.rolling(20).mean(), bars.close.rolling(20).std(ddof=0)
    width = 8*sd/mid.replace(0,np.nan)
    pct = width.rolling(100).apply(lambda x:100*np.count_nonzero(x<=x[-1])/len(x),raw=True).rolling(7).mean()
    bbwp = float(pct.iloc[-1]) if pd.notna(pct.iloc[-1]) else None
    e12, e26 = bars.volume.ewm(span=12,adjust=False).mean(), bars.volume.ewm(span=26,adjust=False).mean()
    pvo = float(((e12-e26)/e26.replace(0,np.nan)*100).iloc[-1])
    up = bool(up_pass)
    return {
        "symbol":symbol,"signal":"BUY" if up else "SELL","trend":"UPTREND" if up else "DOWNTREND",
        "direction":"Uptrend" if up else "Downtrend","price":round(price,2),
        "hourDelta":round(price-float(bars.close.iloc[-3]),2) if timeframe!="D" and len(bars)>=3 else None,
        "previousDay":pday,"previousWeek":pweek,"previousMonth":pmonth,
        "referenceSessionDate":reference_session_date,
        "previousDayProfileDate":previous_day_profile_date,
        "previousWeekProfileStartDate":previous_week_profile_start,
        "previousWeekProfileEndDate":previous_week_profile_end,
        "previousMonthProfileStartDate":previous_month_profile_start,
        "previousMonthProfileEndDate":previous_month_profile_end,
        "priceSource":"Live FYERS LTP" if market_open else "Last completed daily candle close",
        "breaksThrough":"Selected VAH conditions passed" if up else "Selected VAL conditions passed",
        "sessionVwap":round(vwap,2) if vwap is not None else None,
        "supertrend":"GREEN" if st is True else "RED" if st is False else "N/A",
        "ema20":round(float(ema_fast),2) if pd.notna(ema_fast) else None,
        "ema50":round(float(ema_slow),2) if pd.notna(ema_slow) else None,
        "timeframe":"Daily" if timeframe=="D" else "30-minute",
        "volumeDelta1hPct":vdelta,"volumeComparisonTime":volume_time,
        "currentDayVolumeAbove20DayAverage":"PASS" if volume_pass else "FAIL",
        "currentDayVolume":round(volume_value,2) if volume_value is not None else None,
        "averageDailyVolume20Sessions":round(volume_average,2) if volume_average is not None else None,
        "volumeHistorySessions":20 if volume_average is not None else 0,
        "volumeComparisonMethod":"full-day" if timeframe=="D" else "single 30-minute bucket",
        "atr5":round(float(a5.iloc[-1]),3) if pd.notna(a5.iloc[-1]) else None,
        "atr20":round(float(a20.iloc[-1]),3) if pd.notna(a20.iloc[-1]) else None,
        "bbwp":round(bbwp,2) if bbwp is not None else None,
        "bbwpStatus":"Contraction" if bbwp is not None and bbwp<15 else "Expansion" if bbwp is not None else "N/A",
        "pvoPct":round(pvo,2) if np.isfinite(pvo) else None,
        "filterResults":{"uptrend":up_eval,"downtrend":down_eval},
        "selectedFilters":{"uptrend":sorted(up_keys),"downtrend":sorted(down_keys)},
        "rsiChangePct":round(rsi_change,3) if rsi_change is not None else None,
    }
