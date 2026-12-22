import numpy as np
import pandas as pd
BASELINE_SEC = STIMULUS_SEC = RECOVERY_SEC = 180
TOTAL_SEC = 540

def resample_1hz_masked(t, y, t_start=0, t_end=TOTAL_SEC, max_gap_s=30.0):
    grid = np.arange(t_start, t_end + 1, 1.0, dtype=float)
    if len(t) == 0:
        return grid, np.full_like(grid, np.nan)
    if len(t) == 1:
        res = np.full_like(grid, np.nan)
        res[np.isclose(grid, t[0])] = y[0]
        return grid, res

    interp = np.interp(grid, t, y)
    edge_margin = 0.0
    interp[(grid < t[0] - edge_margin) | (grid > t[-1] + edge_margin)] = np.nan

    for i, gap in enumerate(np.diff(t)):
        if gap > max_gap_s:
            interp[(grid > t[i]) & (grid < t[i + 1])] = np.nan
    return grid, interp


def analyze_irregular_segment(rel_t, bpm, events_in=None, offset_s=0.0,
                              b_sec=BASELINE_SEC, s_sec=STIMULUS_SEC, r_sec=RECOVERY_SEC,
                              max_gap_s=30.0, separate_phases=False):
    total_sec = b_sec + s_sec + r_sec
    rel_t = np.asarray(rel_t, dtype=float)
    bpm = np.asarray(bpm, dtype=float)

    in_seg = (rel_t >= 0) & (rel_t <= total_sec)
    n_outliers = int((in_seg & ((bpm < 25) | (bpm > 240))).sum())

    valid = (rel_t >= -5) & (rel_t <= total_sec + 5) & (bpm >= 25) & (bpm <= 240)
    t = rel_t[valid]
    y = bpm[valid]

    grid, y1 = resample_1hz_masked(t, y, 0, total_sec, max_gap_s=max_gap_s)

    if separate_phases:
        # Do not interpolate across non-contiguous original phases.
        y1[:] = np.nan
        for lo, hi in [(0, b_sec), (b_sec, b_sec+s_sec), (b_sec+s_sec, total_sec)]:
            mask = (t >= lo) & (t < hi)
            g, vals = resample_1hz_masked(t[mask], y[mask], lo, hi-1, max_gap_s=max_gap_s)
            y1[(grid >= lo) & (grid < hi)] = vals

    def stage_stats(lo, hi):
        raw_m = (t >= lo) & (t < hi)
        vals = y1[(grid >= lo) & (grid < hi)]
        ok = vals[~np.isnan(vals)]
        cov = float(len(ok) / max(1, hi - lo))
        t_s = t[raw_m]
        diffs = np.diff(t_s) if len(t_s) >= 2 else np.array([])
        return {
            'n_raw': int(raw_m.sum()),
            'coverage': cov,
            'mean': float(np.mean(ok)) if len(ok) > 0 else None,
            'sd': float(np.std(ok, ddof=1)) if len(ok) >= 2 else (0.0 if len(ok) == 1 else None),
            'peak': float(np.max(ok)) if len(ok) > 0 else None,
            'min': float(np.min(ok)) if len(ok) > 0 else None,
            'med_dt': float(np.median(diffs)) if len(diffs) > 0 else None,
            'max_gap': float(np.max(diffs)) if len(diffs) > 0 else None,
        }

    b_stat = stage_stats(0, b_sec)
    s_stat = stage_stats(b_sec, b_sec + s_sec)
    r_stat = stage_stats(b_sec + s_sec, total_sec)

    if b_stat['mean'] is None or s_stat['mean'] is None:
        raise ValueError('Baseline 或 Stimulus 區段有效資料不足（請確認 CSV 時間範圍是否與該影片對齊，且手錶有開啟體能訓練記錄）。')

    base_mean = b_stat['mean']
    base_sd = b_stat['sd'] if b_stat['sd'] is not None else 0.0

    # 修正恢復時間計算：基準或恢復期涵蓋率不足直接判為 insufficient；開頭 15 秒平均已在基準容許值內則判為 at_baseline（0 秒）
    tol = 5.0
    rec_time = None
    rec_status = 'not_reached'
    rec_rebound_bpm = None
    if b_stat['coverage'] < 0.5 or r_stat['coverage'] < 0.5:
        rec_status = 'insufficient'
    else:
        r_y = y1[b_sec + s_sec:total_sec + 1]
        early_ok = r_y[:60][~np.isnan(r_y[:60])]
        late_ok = r_y[-60:][~np.isnan(r_y[-60:])]
        if len(early_ok) >= 15 and len(late_ok) >= 15:
            rec_rebound_bpm = round(float(np.mean(late_ok) - np.mean(early_ok)), 1)

        within = np.isfinite(r_y) & (np.abs(r_y - base_mean) <= tol)
        for idx in range(len(within) - 30):
            if within[idx:idx+31].all():
                rec_time = float(idx)
                rec_status = 'at_baseline' if idx == 0 else 'recovered'
                break

    t_all = t[(t >= 0) & (t <= total_sec)]
    all_diffs = np.diff(t_all) if len(t_all) >= 2 else np.array([])
    min_dt = float(np.min(all_diffs)) if len(all_diffs) > 0 else None
    med_dt = float(np.median(all_diffs)) if len(all_diffs) > 0 else None
    max_dt = float(np.max(all_diffs)) if len(all_diffs) > 0 else None

    min_cov = min(b_stat['coverage'], s_stat['coverage'], r_stat['coverage'])
    if min_cov >= 0.8 and (max_dt is None or max_dt <= 30) and n_outliers == 0:
        qc_level, qc_label = 'good', '良好'
    elif min_cov >= 0.5 and (max_dt is None or max_dt <= 60):
        qc_level, qc_label = 'warn', '尚可（間隔偏長）'
    else:
        qc_level, qc_label = 'bad', '不足（有斷訊）'

    ev_out = []
    ev_skipped = []
    for item in (events_in or []):
        if isinstance(item, dict):
            raw_s = float(item['rel_s'])
            lbl = str(item.get('label', '')).strip()
        else:
            raw_s = float(item)
            lbl = ''
        ev_val = raw_s + float(offset_s)
        if 30 <= ev_val <= s_sec - 30:
            ev_abs = b_sec + ev_val
            pre_v = y1[(grid >= ev_abs - 30) & (grid < ev_abs)]
            post_v = y1[(grid >= ev_abs) & (grid < ev_abs + 30)]
            pre_v = pre_v[~np.isnan(pre_v)]
            post_v = post_v[~np.isnan(post_v)]
            if len(pre_v) >= 5 and len(post_v) >= 5:
                ev_out.append({
                    'event_s': round(ev_val, 1),
                    'label': lbl,
                    'pre_mean': round(float(np.mean(pre_v)), 1),
                    'post_mean': round(float(np.mean(post_v)), 1),
                    'diff': round(float(np.mean(post_v) - np.mean(pre_v)), 1),
                })
            else:
                ev_skipped.append({'event_s': round(ev_val, 1), 'label': lbl, 'why': '該處資料斷訊'})
        else:
            ev_skipped.append({'event_s': round(ev_val, 1), 'label': lbl, 'why': '距頭尾不足 30 秒'})

    step_idx = np.arange(0, len(grid), 3)
    curve_grid = [
        {'t': int(grid[i]), 'bpm': None if np.isnan(y1[i]) else round(float(y1[i]), 1)}
        for i in step_idx
    ]
    raw_pts = [
        {'t': round(float(t[i]), 1), 'bpm': round(float(y[i]), 1)}
        for i in range(len(t)) if 0 <= t[i] <= total_sec
    ]

    metrics = {
        'base_mean': round(base_mean, 2),
        'base_sd': round(base_sd, 2),
        'stim_mean': round(s_stat['mean'], 2),
        'stim_sd': round(s_stat['sd'] or 0.0, 2),
        'stim_peak': round(s_stat['peak'], 2),
        'stim_min': round(s_stat['min'], 2),
        'mean_delta': round(s_stat['mean'] - base_mean, 2),
        'peak_delta': round(s_stat['peak'] - base_mean, 2),
        'rec_mean': round(r_stat['mean'], 2) if r_stat['mean'] is not None else None,
        'rec_rebound_bpm': rec_rebound_bpm,
        'recovery_time': rec_time,
        'rec_status': rec_status,
        'recovery_tol': round(tol, 2),
        'n_raw': int(len(t_all)),
        'n_outliers': n_outliers,
        'min_dt': round(min_dt, 1) if min_dt is not None else None,
        'med_dt': round(med_dt, 1) if med_dt is not None else None,
        'max_dt': round(max_dt, 1) if max_dt is not None else None,
        'cov_b': round(b_stat['coverage'] * 100, 1),
        'cov_s': round(s_stat['coverage'] * 100, 1),
        'cov_r': round(r_stat['coverage'] * 100, 1),
        'qc_level': qc_level,
        'qc_label': qc_label,
    }
    def area(v):
        a, z = v[:-1], v[1:]
        ok = np.isfinite(a) & np.isfinite(z)
        a, z = a[ok], z[ok]
        if not len(a): return None, None, 0
        den = np.abs(a) + np.abs(z)
        cross = np.divide(a*a+z*z, 2*den, out=np.zeros_like(den), where=den>0)
        return float(np.sum((a+z)/2)), float(np.sum(np.where(a*z>=0, den/2, cross))), int(len(a))
    sv = y1[b_sec:b_sec+s_sec] - base_mean
    rv = y1[b_sec+s_sec:total_sec] - base_mean
    auc, absolute_auc, span = area(sv)
    recovery_auc, _, _ = area(rv)
    slopes = np.diff(sv); slopes = slopes[np.isfinite(slopes)]
    metrics.update(min_delta=float(np.nanmin(sv)), absolute_mean=float(np.nanmean(np.abs(sv))),
        percent_change=float(100*np.nanmean(sv)/base_mean), sd_recovery=r_stat['sd'],
        auc=auc, absolute_auc=absolute_auc, normalized_auc=auc/span if span else None,
        auc_observed_seconds=span, max_slope=float(max(slopes)) if len(slopes) else None,
        min_slope=float(min(slopes)) if len(slopes) else None, peak_time=int(np.nanargmax(sv)),
        recovery_auc=recovery_auc, recovery_delta=float(np.nanmean(rv)) if np.isfinite(rv).any() else None)
    return metrics, ev_out, ev_skipped, curve_grid, raw_pts


