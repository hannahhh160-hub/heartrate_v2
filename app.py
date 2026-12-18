# ==========================================
# 3. 真實手錶 CSV 解析與不固定間隔分析引擎
# ==========================================
def parse_hr_csv(uploaded_file):
    df = pd.read_csv(uploaded_file)
    cols_lower = {c.lstrip('\ufeff').strip().lower(): c for c in df.columns}

    ts_col = next(
        (orig for low, orig in cols_lower.items()
         if 'timestamp' in low or ('time' in low and low != 'time_s' and 'since' not in low)),
        None
    )
    hr_col = next(
        (orig for low, orig in cols_lower.items()
         if 'heart rate' in low or 'bpm' in low or low in ('hr', 'heart_rate_bpm')),
        None
    )
    sec_col = cols_lower.get('time_s')

    if hr_col is None:
        raise ValueError(f'找不到心率欄位（目前欄位：{list(df.columns)}）。請確認包含 Heart rate (BPM) 或 heart_rate_bpm。')

    if ts_col is not None:
        dt_utc = pd.to_datetime(df[ts_col], utc=True, errors='coerce')
        valid = dt_utc.notna()
        out = pd.DataFrame({
            'dt_tpe': dt_utc[valid].dt.tz_convert(TPE),
            'bpm': pd.to_numeric(df.loc[valid, hr_col], errors='coerce'),
        }).dropna(subset=['bpm'])
        out = out.sort_values('dt_tpe').drop_duplicates(subset=['dt_tpe'], keep='first').reset_index(drop=True)
        if out.empty:
            raise ValueError('Timestamp 或心率欄位沒有可用數值。')
        return out, 'timestamp'
    elif sec_col is not None:
        out = pd.DataFrame({
            'time_s': pd.to_numeric(df[sec_col], errors='coerce'),
            'bpm': pd.to_numeric(df[hr_col], errors='coerce'),
        }).dropna()
        out = out.sort_values('time_s').drop_duplicates(subset=['time_s'], keep='first').reset_index(drop=True)
        if out.empty:
            raise ValueError('time_s 或心率欄位沒有可用數值。')
        return out, 'relative'
    else:
        raise ValueError(f'無法辨識時間欄位（目前欄位：{list(df.columns)}）。請提供含 Timestamp 或 time_s 的 CSV。')


def resample_1hz_masked(t, y, t_start=0, t_end=TOTAL_SEC, max_gap_s=30.0):
    grid = np.arange(t_start, t_end + 1, 1.0, dtype=float)
    if len(t) == 0:
        return grid, np.full_like(grid, np.nan)
    if len(t) == 1:
        res = np.full_like(grid, np.nan)
        res[np.abs(grid - t[0]) <= max_gap_s / 2] = y[0]
        return grid, res

    interp = np.interp(grid, t, y)
    edge_margin = 10.0
    interp[(grid < t[0] - edge_margin) | (grid > t[-1] + edge_margin)] = np.nan

    for i, gap in enumerate(np.diff(t)):
        if gap > max_gap_s:
            interp[(grid > t[i]) & (grid < t[i + 1])] = np.nan
    return grid, interp


def analyze_irregular_segment(rel_t, bpm, events_in=None, offset_s=0.0,
                              b_sec=BASELINE_SEC, s_sec=STIMULUS_SEC, r_sec=RECOVERY_SEC,
                              max_gap_s=30.0):
    total_sec = b_sec + s_sec + r_sec
    rel_t = np.asarray(rel_t, dtype=float)
    bpm = np.asarray(bpm, dtype=float)

    in_seg = (rel_t >= 0) & (rel_t <= total_sec)
    n_outliers = int((in_seg & ((bpm < 25) | (bpm > 240))).sum())

    valid = (rel_t >= -5) & (rel_t <= total_sec + 5) & (bpm >= 25) & (bpm <= 240)
    t = rel_t[valid]
    y = bpm[valid]

    grid, y1 = resample_1hz_masked(t, y, 0, total_sec, max_gap_s=max_gap_s)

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
    tol = max(2.0, 0.25 * base_sd)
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

        first_15 = r_y[:15][~np.isnan(r_y[:15])]
        if len(first_15) >= 5 and float(np.mean(first_15)) <= (base_mean + tol):
            rec_time = 0.0
            rec_status = 'at_baseline'
        else:
            r_smooth = pd.Series(r_y).rolling(window=15, min_periods=5).mean().to_numpy()
            within = r_smooth <= (base_mean + tol)
            consec = 0
            for idx, ok in enumerate(within):
                if ok:
                    consec += 1
                    if consec >= 10:
                        start_idx = max(0, idx - 9)
                        rec_time = float(start_idx)
                        rec_status = 'at_baseline' if start_idx <= 4 else 'recovered'
                        break
                else:
                    consec = 0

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
            post_v = y1[(grid >= ev_abs) & (grid <= ev_abs + 30)]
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
    return metrics, ev_out, ev_skipped, curve_grid, raw_pts


# ==========================================
# 4. Olive Young 風格視覺報告生成器（含個人總結與覺察建議）
# ==========================================
def pill_style_for_delta(delta, qc_level='good'):
    if qc_level == 'bad':
        return ('#F3F4F6', '#6B7280', '資料不足（僅供參考）')
    if delta >= 6:
        return ('#EE3E68', '#FFFFFF', '明顯上升')
    elif delta >= 2.5:
        return ('#FF7E7E', '#FFFFFF', '輕微上升')
    elif delta > -2.5:
        return ('#E8F8DC', '#2D6A1F', '平穩波動')
    else:
        return ('#DDF3FF', '#0C5E8A', '明顯下降')


def pill_style_for_peak(peak_delta, qc_level='good'):
    if qc_level == 'bad':
        return ('#F3F4F6', '#6B7280', '資料不足（僅供參考）')
    if peak_delta >= 12:
        return ('#EE3E68', '#FFFFFF', '波動劇烈')
    elif peak_delta >= 6:
        return ('#FF7E7E', '#FFFFFF', '波動明顯')
    elif peak_delta >= 2:
        return ('#FFF1B8', '#854D0E', '輕微起伏')
    else:
        return ('#E8F8DC', '#2D6A1F', '相當平穩')


def pill_style_for_recovery(m):
    st_code = m.get('rec_status', 'not_reached')
    rt = m.get('recovery_time')
    if st_code == 'insufficient' or m.get('qc_level') == 'bad':
        return ('#F3F4F6', '#6B7280', '資料不足（難以判定）')
    if st_code == 'at_baseline' or (rt is not None and rt == 0):
        return ('#E8F8DC', '#2D6A1F', '結束時已低於基準')
    if rt is None:
        return ('#EE3E68', '#FFFFFF', '180s 內未達標')
    if rt <= 45:
        return ('#E8F8DC', '#2D6A1F', f'{rt:.0f} 秒 · 迅速回穩')
    elif rt <= 105:
        return ('#FFF1B8', '#854D0E', f'{rt:.0f} 秒 · 正常回穩')
    else:
        return ('#FF7E7E', '#FFFFFF', f'{rt:.0f} 秒 · 回穩偏慢')


def build_summary_and_tips(ordered):
    valid = [r for r in ordered if r['metrics'].get('qc_level') != 'bad' and r['metrics'].get('cov_b', 0) >= 50]
    bad_segs = [r for r in ordered if r not in valid]
    pool = valid if valid else ordered

    strongest = max(pool, key=lambda r: abs(r['metrics']['mean_delta']))
    st_m = strongest['metrics']
    st_cond = strongest['condition']
    st_delta = st_m['mean_delta']
    st_tens_d = strongest['post']['緊張'] - strongest['pre']['緊張']
    st_val_d = strongest['post']['愉悅'] - strongest['pre']['愉悅']

    horror_item = next((r for r in valid if r['condition'] == '恐怖影片'), None)
    relax_item = next((r for r in valid if r['condition'] == '放鬆影片'), None)
    funny_item = next((r for r in valid if r['condition'] == '搞笑影片'), None)

    has_decel_mismatch = False
    if horror_item:
        hm = horror_item['metrics']
        h_tens_d = horror_item['post']['緊張'] - horror_item['pre']['緊張']
        h_val_d = horror_item['post']['愉悅'] - horror_item['pre']['愉悅']
        if hm['mean_delta'] <= -2.5 and (h_tens_d > 0 or h_val_d < 0 or horror_item['post']['喚醒'] >= 5):
            has_decel_mismatch = True

    parts = []
    if has_decel_mismatch:
        hm = horror_item['metrics']
        parts.append(
            f"你的主觀感受與影片設定方向相符（恐怖影片後緊張 {horror_item['post']['緊張']} 分／{horror_item['post']['緊張']-horror_item['pre']['緊張']:+d}、愉悅 {horror_item['post']['愉悅']} 分／{horror_item['post']['愉悅']-horror_item['pre']['愉悅']:+d}），"
            f"但整段平均心率反而下降 <strong>{abs(hm['mean_delta']):.1f} BPM</strong>（峰值仍出現 <strong>{hm['peak_delta']:+.1f} BPM</strong> 波動）。"
            f"這不代表你「沒感覺」：高度專注緊張時的屏息、僵住或「警覺性心率減速（orienting / freezing）」，都可能讓平均心率低於基準，尤其當基準線偏高（{hm['base_mean']:.1f} BPM）時更明顯。"
        )
    elif st_delta >= 2.5:
        parts.append(
            f"在資料品質較穩定的片段中，<strong>{html.escape(st_cond)}</strong>對你的平均心率帶動最明顯（{st_delta:+.1f} BPM，峰值 {st_m['peak_delta']:+.1f} BPM），"
            f"主觀緊張變化 {st_tens_d:+d} 分、愉悅變化 {st_val_d:+d} 分。"
        )
    else:
        parts.append(
            f"整體來看，你在三段影片之間的平均心率差異相對溫和（最明顯為 <strong>{html.escape(st_cond)}</strong>，{st_delta:+.1f} BPM），"
            f"主觀評分與瞬間峰值起伏更能補充呈現你的情緒變化。"
        )

    if bad_segs:
        b_names = '、'.join(f"{html.escape(r['condition'])}（基準涵蓋率 {r['metrics']['cov_b']:.0f}%）" for r in bad_segs)
        parts.append(f"另需留意：<strong>{b_names}</strong> 出現明顯斷訊，上方總覽已排除該段以免拉偏統計判讀。")

    tips = []
    if has_decel_mismatch:
        tips.append(('🧠', '別只看平均心率判斷緊張', '你屬於「主觀覺得緊繃、但平均心率可能持平或下降」的反應型態。日常覺察壓力時，建議同步留意是否屏住呼吸、聳肩或胸口發緊，而不是只看手錶數值高低。'))
    elif st_delta >= 2.5 and st_cond == '恐怖影片':
        tips.append(('😮‍💨', '高張力後的身體降速', '刺激明顯拉高了心率。日常看完緊張內容或遇高壓任務後，可以試著做 1–2 分鐘「吸 4 秒、慢吐 6 秒」呼吸練習，協助自律神經回穩。'))
    else:
        tips.append(('💡', '主客觀訊號一起看最準', '平均心率變化不大不代表沒有情緒波動；把「當下身體體感」與「心率曲線起伏」並排對照，更能找到讓自己放鬆或消耗能量的情境。'))

    rebound_conds = []
    slow_conds = []
    for r in valid:
        m = r['metrics']
        if m.get('rec_status') == 'not_reached':
            slow_conds.append(r['condition'])
        rb = m.get('rec_rebound_bpm')
        if rb is not None and rb >= 4.0:
            rebound_conds.append(f"{r['condition']}（後段回升 {rb:+.1f} BPM）")
    if rebound_conds:
        tips.append(('📈', '留意結束後的延遲回彈', f"恢復期後段心率曾往上回升：{'、'.join(rebound_conds)}。常見於結束後鬆一口氣開始換氣／動身體，或仍有餘悸，下次可延長安靜坐姿並記錄是否有動作。"))
    elif slow_conds:
        tips.append(('⏱️', '拉長高張力後的緩衝時間', f"{'、'.join(slow_conds)}在 3 分鐘內尚未完全回到基準，高壓或緊張情境結束後建議至少留 5 分鐘離開螢幕、做簡單伸展。"))
    else:
        tips.append(('✅', '恢復節奏整體平穩', '資料完整的片段在恢復期多落在基準容許範圍內（或低於基準），維持規律作息與適度休息有助於保持調節彈性。'))

    if relax_item and relax_item['post']['放鬆'] > relax_item['pre']['放鬆']:
        tips.append(('🌿', '保留有效的放鬆習慣', f"放鬆影片後主觀放鬆提升（{relax_item['pre']['放鬆']} → {relax_item['post']['放鬆']}）、緊張下降（{relax_item['pre']['緊張']} → {relax_item['post']['緊張']}），讀書或睡前也可用柔和音樂搭配慢呼吸收尾。"))
    elif funny_item and funny_item['post']['愉悅'] >= 6:
        tips.append(('😄', '善用短片切換情緒', f"搞笑影片讓愉悅度達 {funny_item['post']['愉悅']}/9，適合當作長時間讀書或工作之間的 5 分鐘轉換工具。"))
    else:
        tips.append(('🕒', '留意作息與測試時段', '深夜受測或身體疲勞時，基礎心率與清醒度容易下滑；建議下次於白天精神較穩定的時段再測一次，對照差異。'))

    if bad_segs:
        tips.append(('⌚', '下次量測防斷訊提醒', '本次有片段在開頭缺資料（常見於剛戴緊手錶或剛開啟訓練模式）。下次請先開啟「其他／正念」並等 1–2 分鐘確認心率持續更新，再按開始實驗。'))

    questions = [
        '觀看最緊繃或波動最大的影片時，你有沒有不自覺屏住呼吸、聳肩或身體僵住？',
        '每段開始前的 3 分鐘基準期，腦中是否還在回想剛才的事、或剛滑完手機？',
        '若換在白天精神充足時重測一次，放鬆感與心跳曲線會不會有明顯不同？',
    ]
    return ' '.join(parts), tips, questions


def build_hr_svg(curve_grid, raw_pts, base_mean, events,
                 b_sec=BASELINE_SEC, s_sec=STIMULUS_SEC, r_sec=RECOVERY_SEC):
    total = b_sec + s_sec + r_sec
    W, H = 680, 198
    PL, PR, PT, PB = 44, 16, 22, 28
    cw, ch = W - PL - PR, H - PT - PB

    all_bpms = [p['bpm'] for p in curve_grid if p['bpm'] is not None] + [p['bpm'] for p in raw_pts]
    if base_mean is not None:
        all_bpms.append(base_mean)
    if not all_bpms:
        return '<div style="text-align:center;color:#9CA3AF;padding:20px;">暫無心率曲線資料</div>'

    y_min = math.floor((min(all_bpms) - 4) / 5) * 5
    y_max = math.ceil((max(all_bpms) + 4) / 5) * 5
    if y_max <= y_min:
        y_max = y_min + 10

    def sx(t):
        return PL + (t / total) * cw

    def sy(v):
        return PT + (1 - (v - y_min) / (y_max - y_min)) * ch

    bx, sx_end, rx_end = sx(0), sx(b_sec), sx(b_sec + s_sec)
    w_b, w_s, w_r = sx(b_sec) - sx(0), sx(b_sec + s_sec) - sx(b_sec), sx(total) - sx(b_sec + s_sec)

    grid_svg = []
    for k in range(5):
        val = y_min + (y_max - y_min) * k / 4
        yy = sy(val)
        grid_svg.append(f'<line x1="{PL}" y1="{yy:.1f}" x2="{W-PR}" y2="{yy:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
        grid_svg.append(f'<text x="{PL-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6B7280">{val:.0f}</text>')

    base_svg = ''
    if base_mean is not None:
        by = sy(base_mean)
        base_svg = (
            f'<line x1="{PL}" y1="{by:.1f}" x2="{W-PR}" y2="{by:.1f}" stroke="#4B5563" stroke-width="1.2" stroke-dasharray="5,4"/>'
            f'<text x="{W-PR-6}" y="{max(PT+11, by-5):.1f}" text-anchor="end" font-size="10" fill="#374151" font-weight="600">基準 {base_mean:.1f}</text>'
        )

    paths, cur = [], []
    for pt in curve_grid:
        if pt['bpm'] is None:
            if len(cur) >= 2:
                paths.append('M ' + ' L '.join(cur))
            cur = []
        else:
            cur.append(f"{sx(pt['t']):.1f},{sy(pt['bpm']):.1f}")
    if len(cur) >= 2:
        paths.append('M ' + ' L '.join(cur))
    path_svg = ''.join(
        f'<path d="{d}" fill="none" stroke="#16A34A" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        for d in paths
    )
    dots_svg = ''.join(
        f'<circle cx="{sx(p["t"]):.1f}" cy="{sy(p["bpm"]):.1f}" r="2.0" fill="#FFFFFF" stroke="#15803D" stroke-width="1.1" opacity="0.85"/>'
        for p in raw_pts
    )
    ev_svg = []
    for idx, ev in enumerate(events or [], start=1):
        et = b_sec + float(ev['event_s'])
        if 0 <= et <= total:
            ex = sx(et)
            ev_svg.append(f'<line x1="{ex:.1f}" y1="{PT}" x2="{ex:.1f}" y2="{H-PB}" stroke="#EE3E68" stroke-width="1.4" stroke-dasharray="3,3"/>')
            ev_svg.append(f'<circle cx="{ex:.1f}" cy="{PT+8}" r="7" fill="#EE3E68"/>')
            ev_svg.append(f'<text x="{ex:.1f}" y="{PT+11.5}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#FFFFFF">{idx}</text>')

    x_svg = ''.join(
        f'<text x="{sx(xv):.1f}" y="{H-9}" text-anchor="middle" font-size="10" fill="#6B7280">{xv//60}:{xv%60:02d}</text>'
        for xv in [0, b_sec, b_sec + s_sec, total]
    )

    return f'''
    <svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;">
      <rect x="{bx:.1f}" y="{PT}" width="{w_b:.1f}" height="{ch}" fill="#F3F4F6" opacity="0.9"/>
      <rect x="{sx_end:.1f}" y="{PT}" width="{w_s:.1f}" height="{ch}" fill="#FEF3C7" opacity="0.62"/>
      <rect x="{rx_end:.1f}" y="{PT}" width="{w_r:.1f}" height="{ch}" fill="#DCFCE7" opacity="0.62"/>
      <text x="{bx + w_b/2:.1f}" y="{PT-6}" text-anchor="middle" font-size="10" font-weight="700" fill="#6B7280">Baseline 3m</text>
      <text x="{sx_end + w_s/2:.1f}" y="{PT-6}" text-anchor="middle" font-size="10" font-weight="700" fill="#B45309">Stimulus 5m</text>
      <text x="{rx_end + w_r/2:.1f}" y="{PT-6}" text-anchor="middle" font-size="10" font-weight="700" fill="#15803D">Recovery 3m</text>
      {''.join(grid_svg)}
      <rect x="{PL}" y="{PT}" width="{cw}" height="{ch}" fill="none" stroke="#84E02B" stroke-width="1.4"/>
      {''.join(ev_svg)}
      {base_svg}
      {path_svg}
      {dots_svg}
      {x_svg}
    </svg>'''


def build_quadrant_svg(results):
    W, H = 360, 270
    PL, PR, PT, PB = 42, 22, 22, 38
    cw, ch = W - PL - PR, H - PT - PB

    def sx(val):
        return PL + ((val - 1) / 8.0) * cw

    def sy(ar):
        return PT + (1.0 - (ar - 1) / 8.0) * ch

    mid_x, mid_y = sx(5), sy(5)
    meta = {
        '放鬆影片': ('#22C55E', '放'),
        '搞笑影片': ('#F59E0B', '笑'),
        '恐怖影片': ('#EE3E68', '恐'),
    }
    markers = []
    for item in results:
        val = float(item['post']['愉悅'])
        ar = float(item['post']['喚醒'])
        md = abs(float(item['metrics']['mean_delta']))
        rad = min(20, max(12, 11 + md * 0.8))
        col, badge = meta.get(item['condition'], ('#3B82F6', '影'))
        cx, cy = sx(val), sy(ar)
        markers.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{col}" fill-opacity="0.9" stroke="#FFFFFF" stroke-width="2.4"/>'
            f'<text x="{cx:.1f}" y="{cy+4:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#FFFFFF">{badge}</text>'
        )

    return f'''
    <svg viewBox="0 0 {W} {H}" style="width:100%;max-width:360px;height:auto;display:block;margin:0 auto;">
      <rect x="{PL}" y="{PT}" width="{cw}" height="{ch}" fill="#FAFFF5" stroke="#84E02B" stroke-width="1.8" rx="4"/>
      <line x1="{mid_x:.1f}" y1="{PT}" x2="{mid_x:.1f}" y2="{PT+ch}" stroke="#CBD5E1" stroke-width="1.4" stroke-dasharray="5,5"/>
      <line x1="{PL}" y1="{mid_y:.1f}" x2="{PL+cw}" y2="{mid_y:.1f}" stroke="#CBD5E1" stroke-width="1.4" stroke-dasharray="5,5"/>
      <text x="{PL+8}" y="{PT+15}" font-size="10" fill="#9CA3AF">高喚醒 · 不愉快</text>
      <text x="{PL+cw-8}" y="{PT+15}" text-anchor="end" font-size="10" fill="#9CA3AF">高喚醒 · 愉快</text>
      <text x="{PL+8}" y="{PT+ch-8}" font-size="10" fill="#9CA3AF">低喚醒 · 不愉快</text>
      <text x="{PL+cw-8}" y="{PT+ch-8}" text-anchor="end" font-size="10" fill="#9CA3AF">低喚醒 · 愉快</text>
      <text x="{PL+cw/2:.1f}" y="{H-10}" text-anchor="middle" font-size="11" fill="#4B5563" font-weight="600">愉悅度（1 不愉快 → 9 愉快）</text>
      <text x="14" y="{PT+ch/2:.1f}" text-anchor="middle" font-size="11" fill="#4B5563" font-weight="600" transform="rotate(-90 14 {PT+ch/2:.1f})">喚醒度（1 平靜 → 9 激動）</text>
      {''.join(markers)}
    </svg>'''


def build_olive_young_report(pid, created_at, results):
    safe_pid = html.escape(str(pid))
    safe_date = html.escape(str(created_at))

    order_map = {c: i for i, c in enumerate(VIDEO_CONDITIONS)}
    ordered = sorted(results, key=lambda r: order_map.get(r['condition'], 99))

    valid = [r for r in ordered if r['metrics'].get('qc_level') != 'bad' and r['metrics'].get('cov_b', 0) >= 50]
    pool = valid if valid else ordered
    excluded_note = '（已排除斷訊片段）' if valid and len(valid) < len(ordered) else ''

    avg_base = np.mean([r['metrics']['base_mean'] for r in pool])
    strongest = max(pool, key=lambda r: abs(r['metrics']['mean_delta']))
    max_peak = max(pool, key=lambda r: r['metrics']['peak_delta'])

    def rec_sort_key(r):
        st_code = r['metrics'].get('rec_status')
        rt = r['metrics'].get('recovery_time')
        if st_code == 'not_reached':
            return 9999.0
        if st_code == 'insufficient' or rt is None:
            return -2.0
        return float(rt)

    slowest_rec = max(pool, key=rec_sort_key)

    st_delta = strongest['metrics']['mean_delta']
    st_bg, st_fg, _ = pill_style_for_delta(st_delta, strongest['metrics'].get('qc_level', 'good'))
    rec_bg, rec_fg, rec_txt = pill_style_for_recovery(slowest_rec['metrics'])

    if strongest['condition'] == '放鬆影片' and st_delta <= 0:
        sync_bg, sync_fg, sync_txt = ('#E8F8DC', '#2D6A1F', '身體隨影片放鬆')
    elif strongest['condition'] in ('搞笑影片', '恐怖影片') and strongest['post']['喚醒'] >= 6 and st_delta >= 2.5:
        sync_bg, sync_fg, sync_txt = ('#FFF1B8', '#854D0E', '主客觀皆偏激動')
    elif strongest['condition'] == '恐怖影片' and st_delta <= -2.5 and strongest['post']['緊張'] > strongest['pre']['緊張']:
        sync_bg, sync_fg, sync_txt = ('#E0F2FE', '#075985', '主觀緊張·心率下降')
    else:
        sync_bg, sync_fg, sync_txt = ('#E0F2FE', '#075985', '反應具個人差異')

    def metric_rows(title, row_fn):
        rows_html = []
        for r in ordered:
            bg, fg, txt = row_fn(r)
            rows_html.append(f'''
            <div class="metric-row">
              <div class="metric-name">{html.escape(r['condition'])} <span class="slot-tag">({html.escape(r['slot'])})</span></div>
              <div class="metric-pill" style="background:{bg};color:{fg};">{html.escape(txt)}</div>
            </div>''')
        return f'<div class="cat-block"><div class="cat-title">{html.escape(title)}</div>{"".join(rows_html)}</div>'

    mean_rows = metric_rows(
        '平均心率變化（Mean ΔBPM）',
        lambda r: (
            *pill_style_for_delta(r['metrics']['mean_delta'], r['metrics'].get('qc_level', 'good'))[:2],
            f"{r['metrics']['mean_delta']:+.1f} BPM · {pill_style_for_delta(r['metrics']['mean_delta'], r['metrics'].get('qc_level', 'good'))[2]}"
        )
    )
    peak_rows = metric_rows(
        '峰值起伏（Peak ΔBPM）',
        lambda r: (
            *pill_style_for_peak(r['metrics']['peak_delta'], r['metrics'].get('qc_level', 'good'))[:2],
            f"{r['metrics']['peak_delta']:+.1f} BPM · {pill_style_for_peak(r['metrics']['peak_delta'], r['metrics'].get('qc_level', 'good'))[2]}"
        )
    )
    rec_rows = metric_rows(
        '恢復時間（Recovery Time）',
        lambda r: pill_style_for_recovery(r['metrics'])
    )

    summary_html, tips, questions = build_summary_and_tips(ordered)
    tips_html = ''.join(
        f'''<div class="tip-card">
          <div class="tip-head"><span class="tip-ico">{ico}</span><strong>{html.escape(t_title)}</strong></div>
          <div class="tip-body">{html.escape(t_body)}</div>
        </div>'''
        for ico, t_title, t_body in tips
    )
    q_html = ''.join(f'<li>{html.escape(q)}</li>' for q in questions)

    subj_cards = []
    for r in ordered:
        chips = []
        for lb in EMOTION_LABELS:
            v_pre = r['pre'][lb]
            v_post = r['post'][lb]
            diff = v_post - v_pre
            chips.append(
                f'<div class="subj-chip"><span class="sc-lb">{lb}</span>'
                f'<span class="sc-val">{v_post}</span>'
                f'<span class="sc-diff">({diff:+d})</span></div>'
            )
        reason_html = (
            f'<div class="reason-note">受試者備註：{html.escape(r["reason"])}</div>'
            if r.get('reason', '').strip() else ''
        )
        subj_cards.append(f'''
        <div class="subj-box">
          <div class="subj-title">{html.escape(r['condition'])} <span class="slot-tag">觀看順序：{html.escape(r['slot'])}</span></div>
          <div class="subj-grid">{"".join(chips)}</div>
          {reason_html}
        </div>''')

    curve_sections = []
    for r in ordered:
        m = r['metrics']
        qc_col = {'good': '#15803D', 'warn': '#B45309', 'bad': '#BE123C'}.get(m['qc_level'], '#4B5563')
        qc_bg = {'good': '#E8F8DC', 'warn': '#FEF3C7', 'bad': '#FFE4E6'}.get(m['qc_level'], '#F3F4F6')
        dt_desc = f"{m['min_dt']}–{m['max_dt']}s（中位數 {m['med_dt']}s）" if m['med_dt'] is not None else '資料不足'
        off_s = r.get('video_offset_s', 0)
        off_note = f"｜播放偏移 {off_s:+.0f}s" if off_s else ''

        ev_text = ''
        if r.get('events'):
            ev_items = []
            for idx, e in enumerate(r['events'], start=1):
                lbl = html.escape(e.get('label', '').strip())
                lbl_part = f' {lbl}' if lbl else ''
                ev_items.append(f"#{idx}{lbl_part}（{e['event_s']:.0f}s，{e['diff']:+.1f} BPM）")
            ev_text = f'<div class="ev-line">📍 預設事件前後 30 秒變化：{"、".join(ev_items)}</div>'

        manual_ev = r.get('manual_events', [])
        manual_text = ''
        if manual_ev:
            m_str = '、'.join(f'{x}s' for x in manual_ev)
            manual_text = f'<div class="manual-line">⚠️ 現場干擾標記（相對影片開始）：{html.escape(m_str)}</div>'

        curve_sections.append(f'''
        <div class="curve-card">
          <div class="curve-head">
            <div><strong>{html.escape(r['condition'])}</strong> <span class="slot-tag">基準起算 {html.escape(r.get('start_label', ''))}</span></div>
            <span class="qc-badge" style="background:{qc_bg};color:{qc_col};">品管：{html.escape(m['qc_label'])}</span>
          </div>
          {build_hr_svg(r['curve_grid'], r['raw_pts'], m['base_mean'], r.get('events', []))}
          <div class="qc-meta">
            實際筆數 {m['n_raw']} 筆｜採樣間隔 {dt_desc}｜涵蓋率 B {m['cov_b']}% / S {m['cov_s']}% / R {m['cov_r']}%｜異常值 {m['n_outliers']} 筆{off_note}
          </div>
          {ev_text}
          {manual_text}
        </div>''')

    quad_svg = build_quadrant_svg(ordered)

    return f'''<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>HeartSense Report - {safe_pid}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #F4F6F3;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Noto Sans TC", "Microsoft JhengHei", sans-serif;
    color: #1F2937;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .print-bar {{ max-width: 720px; margin: 14px auto 0; padding: 0 12px; display: flex; justify-content: flex-end; }}
  .print-btn {{ background: #111827; color: #FFFFFF; border: none; border-radius: 999px; padding: 8px 18px; font-size: 13px; font-weight: 600; cursor: pointer; }}
  .sheet {{ max-width: 720px; margin: 12px auto 36px; background: #FFFFFF; border-radius: 20px; overflow: hidden; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.06); }}
  .banner {{ background: linear-gradient(135deg, #8CE026 0%, #72CC28 100%); padding: 18px 24px; text-align: center; color: #FFFFFF; }}
  .banner-logo {{ font-size: 24px; font-weight: 800; letter-spacing: 3px; }}
  .banner-sub {{ font-size: 12px; opacity: 0.92; margin-top: 2px; letter-spacing: 0.8px; }}
  .content {{ padding: 20px 26px 26px; }}
  .id-row {{ display: flex; justify-content: center; align-items: center; margin-bottom: 16px; }}
  .id-col {{ flex: 1; text-align: center; }}
  .id-divider {{ width: 1px; height: 32px; background: #CBD5E1; }}
  .id-label {{ font-size: 11.5px; font-weight: 700; color: #4B5563; }}
  .id-val {{ font-size: 14.5px; font-weight: 600; margin-top: 3px; color: #111827; }}
  .hero-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 16px; break-inside: avoid; }}
  .hero-card {{ border: 1.5px solid #E5E7EB; border-radius: 16px; padding: 16px 12px; text-align: center; background: #FFFFFF; }}
  .hero-card.yellow {{ background: #FFE885; border-color: #FFE885; }}
  .hero-label {{ font-size: 13px; font-weight: 700; color: #374151; margin-bottom: 8px; }}
  .hero-big {{ font-size: 24px; font-weight: 800; color: #111827; }}
  .hero-sub {{ font-size: 11px; color: #6B7280; margin-top: 5px; }}
  .focus-card {{ border: 1.5px solid #E5E7EB; border-radius: 16px; padding: 15px 18px; margin-bottom: 18px; text-align: center; break-inside: avoid; }}
  .focus-title {{ font-size: 15px; font-weight: 800; margin-bottom: 12px; color: #111827; }}
  .focus-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .focus-item-label {{ font-size: 11.5px; color: #4B5563; margin-bottom: 6px; font-weight: 600; }}
  .pill {{ display: inline-block; padding: 6px 12px; border-radius: 999px; font-size: 11.5px; font-weight: 700; line-height: 1.2; }}
  .cat-block {{ margin-bottom: 16px; break-inside: avoid; }}
  .cat-title {{ font-size: 15px; font-weight: 800; color: #111827; margin-bottom: 8px; padding-bottom: 3px; border-bottom: 1.5px solid #F3F4F6; }}
  .metric-row {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin: 7px 0; }}
  .metric-name {{ font-size: 13.5px; font-weight: 600; color: #374151; width: 42%; }}
  .slot-tag {{ font-size: 11px; font-weight: 500; color: #9CA3AF; }}
  .metric-pill {{ width: 58%; text-align: center; padding: 8px 10px; border-radius: 10px; font-size: 12.5px; font-weight: 700; }}
  .summary-card {{ background: #F8FAF5; border: 1.5px solid #CBE7AD; border-radius: 16px; padding: 16px 18px; margin: 16px 0 18px; break-inside: avoid; }}
  .summary-lead {{ font-size: 13px; line-height: 1.65; color: #1F2937; margin: 6px 0 12px; }}
  .tips-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .tip-card {{ background: #FFFFFF; border: 1px solid #E2F0D3; border-radius: 12px; padding: 10px 12px; }}
  .tip-head {{ font-size: 12.5px; color: #111827; margin-bottom: 4px; }}
  .tip-ico {{ margin-right: 5px; }}
  .tip-body {{ font-size: 11.5px; line-height: 1.55; color: #4B5563; }}
  .reflect-box {{ margin-top: 10px; padding: 9px 12px; background: #FFFFFF; border-radius: 10px; border: 1px dashed #B9DC93; font-size: 11.5px; color: #374151; }}
  .reflect-box ul {{ margin: 5px 0 0; padding-left: 18px; line-height: 1.55; }}
  .quad-wrap {{ margin: 18px 0; text-align: center; break-inside: avoid; }}
  .quad-legend {{ display: flex; justify-content: center; flex-wrap: wrap; gap: 14px; margin-top: 6px; font-size: 11.5px; color: #4B5563; }}
  .leg-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  .subj-box {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 10px 12px; margin-bottom: 8px; background: #FCFCFB; break-inside: avoid; }}
  .subj-title {{ font-size: 13px; font-weight: 700; margin-bottom: 6px; }}
  .subj-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; }}
  .subj-chip {{ background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 9px; padding: 5px 3px; text-align: center; }}
  .sc-lb {{ display: block; font-size: 10.5px; color: #6B7280; }}
  .sc-val {{ font-size: 14.5px; font-weight: 800; color: #111827; }}
  .sc-diff {{ font-size: 10.5px; color: #16A34A; margin-left: 2px; font-weight: 600; }}
  .reason-note {{ margin-top: 6px; font-size: 11.5px; color: #4B5563; background: #F9FAFB; padding: 5px 9px; border-radius: 7px; }}
  .curve-card {{ border: 1px solid #E5E7EB; border-radius: 14px; padding: 11px 14px; margin-bottom: 11px; break-inside: avoid; }}
  .curve-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; font-size: 13.5px; }}
  .qc-badge {{ font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; }}
  .qc-meta {{ font-size: 10.5px; color: #6B7280; margin-top: 4px; }}
  .ev-line {{ font-size: 11.5px; color: #BE123C; margin-top: 4px; font-weight: 600; }}
  .manual-line {{ font-size: 11px; color: #B45309; margin-top: 3px; }}
  .disclaimer {{ margin-top: 14px; padding: 11px 14px; border-radius: 12px; background: #F8FAF6; border: 1px solid #DCEFC8; font-size: 11.2px; line-height: 1.55; color: #4B5563; break-inside: avoid; }}
  .page-break {{ page-break-before: always; break-before: page; }}
  @media (max-width: 560px) {{
    .hero-grid, .focus-grid, .tips-grid {{ grid-template-columns: 1fr; }}
    .subj-grid {{ grid-template-columns: repeat(3, 1fr); }}
    .metric-row {{ flex-direction: column; align-items: stretch; gap: 4px; }}
    .metric-name, .metric-pill {{ width: 100%; }}
  }}
  @media print {{
    @page {{ size: A4; margin: 10mm; }}
    body {{ background: #FFFFFF; }}
    .print-bar {{ display: none; }}
    .sheet {{ margin: 0; box-shadow: none; border-radius: 0; max-width: 100%; }}
    .content {{ padding: 14px 18px 14px; }}
  }}
</style>
</head>
<body>
  <div class="print-bar">
    <button class="print-btn" onclick="window.print()">列印 / 另存為 PDF</button>
  </div>
  <div class="sheet">
    <div class="banner">
      <div class="banner-logo">HEARTSENSE</div>
      <div class="banner-sub">個人心率與情緒覺察報告（180s / 300s / 180s）</div>
    </div>
    <div class="content">
      <div class="id-row">
        <div class="id-col">
          <div class="id-label">受試者編號</div>
          <div class="id-val">{safe_pid}</div>
        </div>
        <div class="id-divider"></div>
        <div class="id-col">
          <div class="id-label">分析時間（台灣 UTC+8）</div>
          <div class="id-val">{safe_date}</div>
        </div>
      </div>

      <div class="hero-grid">
        <div class="hero-card">
          <div class="hero-label">基準平均心率{excluded_note}</div>
          <div class="hero-big">{avg_base:.1f} <span style="font-size:14px;font-weight:700;">BPM</span></div>
          <div class="hero-sub">最大瞬間波動：{html.escape(max_peak['condition'])} {max_peak['metrics']['peak_delta']:+.1f} BPM</div>
        </div>
        <div class="hero-card yellow">
          <div class="hero-label">生理變化最明顯</div>
          <div class="hero-big">{html.escape(strongest['condition'])}</div>
          <div class="hero-sub">平均變化 {st_delta:+.1f} BPM（非單一情緒診斷）</div>
        </div>
      </div>

      <div class="focus-card">
        <div class="focus-title">Your Focus Area · 本次觀察重點</div>
        <div class="focus-grid">
          <div>
