import streamlit as st
import pandas as pd
import sqlite3
import json
import time
from datetime import datetime
from analysis import analyze, event_analysis
from report import make_pdf

st.set_page_config(page_title='HeartSense v2', layout='wide')

# 資料庫初始化
con = sqlite3.connect('heartsense.db')
con.execute('CREATE TABLE IF NOT EXISTS sessions (pid TEXT, sid TEXT, condition TEXT, payload TEXT, PRIMARY KEY(pid,sid))')

# 初始化狀態機變數
defaults = {
    'step': 1,               # 1:前測, 2:實驗計時, 3:後測, 4:完成交還
    'stage': 'ready',        # ready, baseline, stimulus, recovery
    'stage_start': None,
    'baseline_clock': '',
    'recorded_events': [],
    'pre_data': None,
    'post_data': None
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# 側邊欄：模式切換與實驗參數設定
with st.sidebar:
    st.header('HeartSense 控制台')
    mode = st.radio('操作模式', ['受試者實驗流程', '研究員分析與報告後台'])
    st.divider()
    
    st.subheader('階段時間設定（秒）')
    lock_cfg = st.session_state['step'] > 1
    b = st.number_input('Baseline 基準靜坐', min_value=10, value=180, step=5, disabled=lock_cfg)
    s = st.number_input('Stimulus 刺激播放', min_value=10, value=300, step=5, disabled=lock_cfg)
    r = st.number_input('Recovery 靜坐恢復', min_value=10, value=240, step=5, disabled=lock_cfg)
    
    st.divider()
    if st.button('🔄 開新場次（重置所有狀態）', use_container_width=True):
        for k, v in defaults.items():
            st.session_state[k] = [] if isinstance(v, list) else v
        st.rerun()

labels = ['愉悅', '喚醒', '緊張', '興奮', '放鬆']

# ==========================================
# 模式 A：受試者實驗流程（嚴格分步鎖定，防偷看）
# ==========================================
if mode == '受試者實驗流程':
    st.title('HeartSense 個人情緒覺察實驗')
    
    # 頂部進度條
    step_names = ['① 實驗前測問卷', '② 實驗進行與計時', '③ 實驗後測問卷', '④ 完成並交還電腦']
    cols = st.columns(4)
    for idx, name in enumerate(step_names, start=1):
        if idx < st.session_state['step']:
            cols[idx - 1].success(f'✅ {name}')
        elif idx == st.session_state['step']:
            cols[idx - 1].info(f'👉 **{name}**')
        else:
            cols[idx - 1].caption(f'🔒 {name}')
    st.divider()

    # --- 步驟 1：實驗前測（提交後即鎖定） ---
    if st.session_state['step'] == 1:
        c1, c2, c3 = st.columns(3)
        pid = c1.text_input('匿名受試者編號（例如 P001）')
        sid = c2.text_input('場次編號（例如 S001）')
        condition = c3.selectbox('本場次刺激條件', ['放鬆影片', '搞笑影片', '恐怖影片', '合作遊戲', '競爭遊戲', '限時遊戲', '輕鬆遊戲'])
        
        with st.form('pre_form'):
            st.subheader('實驗前：預期感受評估')
            st.caption('愉悅：1 不愉快、9 愉快；喚醒：1 平靜、9 激動；緊張／興奮／放鬆：1 完全沒有、7 非常強烈。')
            pre = {k: st.slider(k, 1, 9 if k in labels[:2] else 7, 4, key='pre_' + k) for k in labels}
            if st.form_submit_button('確認並鎖定實驗前問卷', type='primary'):
                if not pid.strip() or not sid.strip():
                    st.error('請先填寫「匿名受試者編號」與「場次編號」再提交！')
                else:
                    st.session_state['pre_data'] = (pid.strip(), sid.strip(), condition, pre)
                    st.session_state['step'] = 2
                    st.session_state['stage'] = 'ready'
                    st.rerun()

    # --- 步驟 2：實驗計時引導（不顯示即時心率） ---
    elif st.session_state['step'] == 2:
        pid, sid, condition, _ = st.session_state['pre_data']
        st.info(f'🔒 前測已鎖定｜受試者：**{pid}** ｜場次：**{sid}** ｜條件：**{condition}**')
        
        stage = st.session_state['stage']
        if stage == 'ready':
            st.subheader('準備開始量測')
            st.write('1. 請確認手錶已正確佩戴並開始記錄心率。')
            st.write('2. 實驗過程中請保持坐姿穩定，**請勿低頭查看手錶即時心率**以免影響反應。')
            if st.button('▶️ 開始計時（進入 Baseline 靜坐階段）', type='primary'):
                st.session_state['stage'] = 'baseline'
                st.session_state['stage_start'] = time.time()
                st.session_state['baseline_clock'] = datetime.now().strftime('%H:%M:%S')
                st.session_state['recorded_events'] = []
                st.rerun()
        else:
            stage_cfg = {
                'baseline': ('第一階段：Baseline 基準靜坐', b, '請保持安靜坐姿休息，放鬆心情，不交談也不滑手機。', 'stimulus'),
                'stimulus': (f'第二階段：Stimulus 刺激進行中（{condition}）', s, '請專注體驗眼前的影片或遊戲內容。', 'recovery'),
                'recovery': ('第三階段：Recovery 安靜恢復期', r, '刺激已結束。請繼續安靜坐著休息，暫勿交談或操作問卷，以免干擾心率恢復。', 'done')
            }
            title, dur, guide, next_stage = stage_cfg[stage]
            elapsed = int(time.time() - st.session_state['stage_start'])
            remaining = max(0, dur - elapsed)
            
            st.subheader(title)
            st.warning(guide)
            
            m1, m2 = st.columns(2)
            m1.metric('本階段剩餘時間', f'{remaining // 60:02d} 分 {remaining % 60:02d} 秒')
            m2.metric('Baseline 實際開始時間（供手錶對齊用）', st.session_state['baseline_clock'])
            st.progress(min(1.0, elapsed / dur))
            
            # 刺激期間提供研究員一鍵標記事件秒數
            if stage == 'stimulus':
                if st.button('📍 研究員標記：記錄目前關鍵事件秒數'):
                    st.session_state['recorded_events'].append(elapsed)
                if st.session_state['recorded_events']:
                    st.caption(f"已標記事件時間點（相對刺激開始秒數）：{', '.join(map(str, st.session_state['recorded_events']))}")
            
            st.divider()
            if st.button('⏭️ 結束目前階段（測試快速跳過 / 提早完成用）'):
                if next_stage == 'done':
                    st.session_state['step'] = 3
                else:
                    st.session_state['stage'] = next_stage
                    st.session_state['stage_start'] = time.time()
                st.rerun()
                
            if remaining > 0:
                time.sleep(1)
                st.rerun()
            else:
                if next_stage == 'done':
                    st.session_state['step'] = 3
                else:
                    st.session_state['stage'] = next_stage
                    st.session_state['stage_start'] = time.time()
                st.rerun()

    # --- 步驟 3：實驗後測（恢復期結束後才解鎖） ---
    elif st.session_state['step'] == 3:
        pid, sid, condition, _ = st.session_state['pre_data']
        st.info(f'🔒 實驗已完成｜受試者：**{pid}** ｜場次：**{sid}** ｜條件：**{condition}**')
        
        with st.form('post_form'):
            st.subheader('實驗後：回想剛才刺激期間的實際感受')
            st.caption('愉悅：1 不愉快、9 愉快；喚醒：1 平靜、9 激動；緊張／興奮／放鬆：1 完全沒有、7 非常強烈。')
            post = {k: st.slider(k, 1, 9 if k in labels[:2] else 7, 4, key='post_' + k) for k in labels}
            reason = st.text_input('哪個片段或事件最影響你的感受？可能原因是什麼？（選填）')
            if st.form_submit_button('提交實驗後問卷', type='primary'):
                st.session_state['post_data'] = (pid, sid, condition, post, reason)
                st.session_state['step'] = 4
                st.rerun()

    # --- 步驟 4：完成並交還電腦 ---
    elif st.session_state['step'] == 4:
        pid, sid, condition, _ = st.session_state['pre_data']
        st.success('🎉 感謝你完成本場次實驗與前後問卷！請將電腦交還給研究人員進行後續心率資料匯入。')
        
        ev_str = ','.join(map(str, st.session_state['recorded_events']))
        st.markdown(f"""
        **📋 本場次交接摘要（供研究員核對）：**
        * **受試者／場次／條件**：`{pid}` / `{sid}` / `{condition}`
        * **Baseline 開始時間**：`{st.session_state['baseline_clock']}`
        * **自動標記事件秒數**：`{ev_str if ev_str else '無'}`
        """)
        st.caption('👉 請研究人員從左側邊欄切換至「研究員分析與報告後台」上傳 CSV 並生成報告。')

# ==========================================
# 模式 B：研究員分析與報告後台（需密碼解鎖）
# ==========================================
else:
    st.title('HeartSense 研究員分析與報告後台')
    pwd = st.text_input('請輸入研究員密碼以解鎖後台（預設密碼：0000）', type='password')
    
    if pwd != '0000':
        st.warning('此區域僅供研究人員操作，受試者請勿進入。')
    else:
        # 自動帶入剛完成的受試者資訊，也允許手動修改查詢舊資料
        default_pid = st.session_state['pre_data'][0] if st.session_state['pre_data'] else ''
        default_sid = st.session_state['pre_data'][1] if st.session_state['pre_data'] else ''
        cond_list = ['放鬆影片', '搞笑影片', '恐怖影片', '合作遊戲', '競爭遊戲', '限時遊戲', '輕鬆遊戲']
        default_cond_idx = cond_list.index(st.session_state['pre_data'][2]) if st.session_state['pre_data'] else 0
        default_events = ','.join(map(str, st.session_state['recorded_events']))

        c1, c2, c3 = st.columns(3)
        pid = c1.text_input('匿名受試者編號', value=default_pid)
        sid = c2.text_input('場次編號', value=default_sid)
        condition = c3.selectbox('刺激類型', cond_list, index=default_cond_idx)

        # 顯示問卷鎖定狀態檢查
        q1, q2 = st.columns(2)
        if st.session_state['pre_data'] and st.session_state['pre_data'][:3] == (pid, sid, condition):
            q1.success('✅ 實驗前問卷已鎖定並就緒')
        else:
            q1.error('❌ 尚未完成此場次的實驗前問卷')
            
        if st.session_state['post_data'] and st.session_state['post_data'][:3] == (pid, sid, condition):
            q2.success('✅ 實驗後問卷已鎖定並就緒')
        else:
            q2.error('❌ 尚未完成此場次的實驗後問卷')

        f = st.file_uploader('上傳心率 CSV（欄位：time_s, heart_rate_bpm，從 Baseline 起算）', type='csv')
        events = st.text_input('預先標記事件秒數（相對刺激開始，逗號分隔）', value=default_events)

        if st.button('分析並儲存至資料庫', type='primary'):
            try:
                key = (pid, sid, condition)
                p = st.session_state.get('pre_data')
                q = st.session_state.get('post_data')
                if not pid or not sid or not f or not p or not q or p[:3] != key or q[:3] != key:
                    raise ValueError('請確認已完成同一場次的前後問卷，並已上傳 CSV 檔案！')
                m, d = analyze(pd.read_csv(f), b, s, r)
                ev = [event_analysis(d, b + float(t)) for t in events.split(',') if t.strip() and 30 <= float(t) <= s - 30]
                payload = {'metrics': m, 'pre': p[3], 'post': q[3], 'reason': q[4], 'events': ev, 'curve': d.to_dict('records')}
                con.execute(
                    'INSERT OR REPLACE INTO sessions VALUES (?,?,?,?)',
                    (pid, sid, condition, json.dumps(payload, ensure_ascii=False, allow_nan=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
                )
                con.commit()
                st.success('✅ 分析完成並已成功寫入 heartsense.db！')
            except Exception as e:
                st.error(str(e))

        st.divider()
        if pid:
            rows = con.execute('SELECT sid,condition,payload FROM sessions WHERE pid=?', (pid,)).fetchall()
            records, pages = [], []
            for sid0, name, raw in rows:
                x = json.loads(raw)
                m = x['metrics']
                records.append({'場次': sid0, '刺激': name, **m, '愉悅': x['post']['愉悅'], '喚醒': x['post']['喚醒']})
                delta = x['post']['緊張'] - x['pre']['緊張']
                rec = m['recovery_time']
                text = f'平均心率變化 {m["mean_delta"]:+.1f} BPM；緊張評分比預期改變 {delta:+d} 分。心率不能單獨判定情緒。'
                
                st.subheader(f'{name} / {sid0}')
                st.write(text)
                st.line_chart(pd.DataFrame(x['curve']).set_index('time_s')[['heart_rate_bpm', 'delta']])
                st.write('恢復時間：', '觀察期間未達標' if rec is None else f'{rec:.0f} 秒')
                if x['events']:
                    st.write('事件前後 30 秒分析：', x['events'])
                pages.append((
                    f'{name} / {sid0}',
                    [
                        text,
                        '恢復時間：' + ('未達標' if rec is None else f'{rec:.0f} 秒'),
                        *[f'{k}: {v:.2f}' for k, v in m.items() if v is not None],
                        f'預期：{x["pre"]}；實際：{x["post"]}',
                        '反思：當時有哪些事件或動作可能影響你的感受？'
                    ]
                ))
            if records:
                df = pd.DataFrame(records)
                st.subheader('跨場次比較')
                st.dataframe(df)
                st.bar_chart(df.set_index('場次')[['mean_delta', 'peak_delta', 'sd']])
                st.scatter_chart(df, x='愉悅', y='喚醒', color='刺激')
                c_dl1, c_dl2 = st.columns(2)
                c_dl1.download_button('下載個人分析 CSV', df.to_csv(index=False).encode('utf-8-sig'), f'{pid}_analysis.csv')
                c_dl2.download_button('下載個人 PDF 報告', make_pdf([('HeartSense 個人報告', ['匿名編號：' + pid, '本報告僅描述當次反應，非診斷。'])] + pages), f'{pid}_report.pdf')

con.close()