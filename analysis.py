import numpy as np
import pandas as pd

def analyze(df,b=180,s=300,r=240):
    d=df[['time_s','heart_rate_bpm']].apply(pd.to_numeric,errors='coerce').dropna().sort_values('time_s')
    if d.time_s.duplicated().any(): raise ValueError('時間重複')
    if not d.heart_rate_bpm.between(25,240).all(): raise ValueError('心率超出品質檢查範圍，請確認原始資料')
    phases=[d[(d.time_s>=a)&(d.time_s<z)].copy() for a,z in [(0,b),(b,b+s),(b+s,b+s+r)]]
    for p,length in zip(phases,[b,s,r]):
        if len(p)<2 or len(p)/(length/5)<.8 or p.time_s.diff().max()>10: raise ValueError('資料不足或時間缺口過大')
    base,stim,rec=phases; ref=base.heart_rate_bpm.mean()
    for p in phases: p['delta']=p.heart_rate_bpm-ref
    def auc(p,absolute=False):
        y=p.delta.to_numpy(); dt=np.diff(p.time_s); a=y[:-1]; z=y[1:]
        if not absolute: return float(np.sum(dt*(a+z)/2))
        same=a*z>=0; den=np.abs(a)+np.abs(z); cross=np.divide(a*a+z*z,2*den,out=np.zeros_like(den),where=den>0)
        return float(np.sum(dt*np.where(same,den/2,cross)))
    recovery=None
    for i in range(len(rec)):
        t=rec.time_s.iloc[i]; w=rec[(rec.time_s>=t)&(rec.time_s<=t+30)]
        if len(w)>=7 and w.time_s.iloc[-1]-t>=30 and w.time_s.diff().max()<=5.01 and (w.delta.abs()<=5).all(): recovery=float(t-b-s); break
    slope=stim.delta.diff()/stim.time_s.diff(); span=stim.time_s.iloc[-1]-stim.time_s.iloc[0]
    m={'baseline':ref,'stimulus':stim.heart_rate_bpm.mean(),'recovery_mean':rec.heart_rate_bpm.mean(),'mean_delta':stim.delta.mean(),'peak_delta':stim.delta.max(),'min_delta':stim.delta.min(),'absolute_mean':stim.delta.abs().mean(),'percent_change':100*stim.delta.mean()/ref,'sd_baseline':base.heart_rate_bpm.std(),'sd':stim.heart_rate_bpm.std(),'sd_recovery':rec.heart_rate_bpm.std(),'auc':auc(stim),'absolute_auc':auc(stim,True),'normalized_auc':auc(stim)/span,'max_slope':slope.max(),'min_slope':slope.min(),'peak_time':stim.loc[stim.delta.idxmax(),'time_s']-b,'recovery_time':recovery,'recovery_auc':auc(rec),'recovery_delta':rec.delta.mean(),'coverage':min(100,100*sum(map(len,phases))/((b+s+r)/5))}
    return m,pd.concat(phases)

def event_analysis(d,t):
    pre=d[(d.time_s>=t-30)&(d.time_s<t)]; post=d[(d.time_s>=t)&(d.time_s<t+30)]
    if len(pre)<5 or len(post)<5:return None
    return {'event_time':t,'mean_change':post.heart_rate_bpm.mean()-pre.heart_rate_bpm.mean(),'peak_latency':post.loc[post.heart_rate_bpm.idxmax(),'time_s']-t}



# ==========================================
# 新版：三部影片完整實驗分析
# ==========================================

PHASES = [
    ("baseline", 0, 180),
    ("video1", 180, 360),
    ("recovery1", 360, 540),
    ("video2", 540, 720),
    ("recovery2", 720, 900),
    ("video3", 900, 1080),
    ("recovery3", 1080, 1260)
]


def analyze_session(df, video_order=None, phase_times=None):

    d = (
        df[["time_s", "heart_rate_bpm"]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_values("time_s")
        .reset_index(drop=True)
    )

    if d.time_s.duplicated().any():
        raise ValueError("時間重複")

    if not np.isfinite(d.to_numpy()).all():
        raise ValueError("資料包含無效數值")

    if not d.heart_rate_bpm.between(25, 240).all():
        raise ValueError("請確認原始心率資料")

    if video_order is None:
        video_order = ["影片1", "影片2", "影片3"]

    if len(video_order) != 3:
        raise ValueError("必須包含三部影片")

    if phase_times is None:
        phase_times = {
            name: (start, end)
            for name, start, end in PHASES
        }

    phase_data = {}
    previous_end = None

    # 切割七個實驗階段

    for name, _, _ in PHASES:

        start, end = phase_times[name]

        if end <= start:
            raise ValueError(f"{name}：時間設定錯誤")

        if previous_end is not None and start < previous_end:
            raise ValueError("實驗階段時間重疊")

        p = d[
            (d.time_s >= start) &
            (d.time_s < end)
        ].copy()

        expected = (end - start) / 5

        if len(p) < 2 or len(p) / expected < 0.8:
            raise ValueError(f"{name}：資料不足")

        if p.time_s.diff().max() > 10:
            raise ValueError(f"{name}：時間缺口過大")

        if p.time_s.iloc[0] - start > 10:
            raise ValueError(f"{name}：缺少開頭資料")

        if end - p.time_s.iloc[-1] > 10:
            raise ValueError(f"{name}：缺少結尾資料")

        p["phase"] = name
        phase_data[name] = p
        previous_end = end

    initial_base = phase_data["baseline"]

    common_ref = float(
        initial_base.heart_rate_bpm.mean()
    )

    results = []

    # 分析三部影片

    for i in range(1, 4):

        stim_name = f"video{i}"
        rec_name = f"recovery{i}"

        stim = phase_data[stim_name]
        rec = phase_data[rec_name]

        local_name = (
            "baseline"
            if i == 1
            else f"recovery{i-1}"
        )

        local_base = phase_data[local_name]

        local_ref = float(
            local_base.heart_rate_bpm.mean()
        )

        stim_start, stim_end = phase_times[stim_name]
        rec_start, rec_end = phase_times[rec_name]

        # 重用原本的 analyze 函式
        # 將各階段時間轉換成單場分析格式

        def run_analysis(base, base_name):

            base_start, base_end = phase_times[base_name]

            b = base_end - base_start
            s = stim_end - stim_start
            r = rec_end - rec_start

            bdata = base.copy()
            sdata = stim.copy()
            rdata = rec.copy()

            bdata["time_s"] -= base_start

            sdata["time_s"] = (
                sdata["time_s"] - stim_start + b
            )

            rdata["time_s"] = (
                rdata["time_s"] - rec_start + b + s
            )

            combined = pd.concat(
                [bdata, sdata, rdata],
                ignore_index=True
            )

            metrics, _ = analyze(combined, b, s, r)

            return metrics

        # 使用共同 Baseline

        metrics = run_analysis(
            initial_base, "baseline"
        )

        # 使用上一段 Recovery 作為局部 Baseline

        local_metrics = run_analysis(
            local_base, local_name
        )

        metrics["local_baseline"] = local_ref

        metrics["local_mean_delta"] = (
            local_metrics["mean_delta"]
        )

        metrics["local_peak_delta"] = (
            local_metrics["peak_delta"]
        )

        metrics["local_auc"] = (
            local_metrics["auc"]
        )

        metrics["local_recovery_time"] = (
            local_metrics["recovery_time"]
        )

        metrics["baseline_shift"] = (
            local_ref - common_ref
        )

        # 轉換為方便 JSON 儲存的數值

        metrics = {
            k: float(v) if v is not None else None
            for k, v in metrics.items()
        }

        results.append({
            "video_number": i,
            "video_name": video_order[i - 1],
            "stimulus_start": stim_start,
            "stimulus_end": stim_end,
            "recovery_start": rec_start,
            "recovery_end": rec_end,
            "metrics": metrics
        })

    # 完整心率資料，每個階段只保留一次

    full_curve = pd.concat(
        list(phase_data.values()),
        ignore_index=True
    ).sort_values("time_s")

    full_curve["delta"] = (
        full_curve.heart_rate_bpm - common_ref
    )

    expected = sum(
        end - start
        for start, end in phase_times.values()
    ) / 5

    summary = {
        "initial_baseline": common_ref,

        "total_duration": float(
            phase_times["recovery3"][1]
            - phase_times["baseline"][0]
        ),

        "coverage": min(
            100,
            100 * len(full_curve) / expected
        ),

        "phase_times": phase_times,

        "videos": results
    }

    return summary, full_curve
