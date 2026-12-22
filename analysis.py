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


