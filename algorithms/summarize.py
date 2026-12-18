"""将两套全参数比较的配对历史评分复算为论文表格，不调用训练模型。
实现内容：1. 核对配置、配对和参数更新。2. 按预先定义的步数计算首次确认达标时间。
3. 在原评价样本中精确比较正负样本对，按日期整组重抽。4. 按档位、种子和仪器导出复核表。
外部依赖仅 NumPy。记录、核查结果和方案从仓库的 data 读取，所有新表格均写入 outputs/tables。
"""
#region 配置、基础工具与文件读写
from pathlib import Path
from itertools import combinations_with_replacement, product
from math import factorial, prod
import hashlib,json,csv
import numpy as np
if not __debug__:
    raise RuntimeError('复算依赖断言校验。请不用 -O 或 -OO 选项运行。')
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'data'
OUT=BASE/'outputs'/'tables'
BUDGETS=[5,10,20,50,100,250,500,1000]
SEEDS=list(range(42,52))
STEPS=[0,1,2,4,8,16,24,32,48,64,80,96]
GROUPS={'低标注':[5,10],'中间段':[20,50],'高标注':[100,250,500,1000],'全部':BUDGETS}
TAGS=['pre','random']
def read_records(device,phase):
    """逐行载入配对记录。以种子与单类样本数为键，重复、错组或缺失均终止。"""
    if phase not in ('main','extended') or device not in ('6015','6026'):
        raise ValueError('未知的数据分组')
    expected=set(product(SEEDS,BUDGETS)) if phase=='main' else {(s,1000) for s in (42,43,44)}
    items={}
    with (ROOT/'records'/f'{phase}_{device}.jsonl').open(encoding='utf-8') as src:
        for line in src:
            record=json.loads(line)
            identity=(record['seed'],record['b'])
            if record['cohort']!=device or identity not in expected or identity in items:
                raise ValueError(f'配对标识异常 {device} {phase} {identity}')
            items[identity]=record
    if set(items)!=expected:
        raise ValueError(f'{device} {phase} 缺少配对记录 {expected-set(items)}')
    return items

def dump(name,rows):
    """带列名导出，保留双精度浮点数。空白达标步代表观察结束仍未确认。"""
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def frac_key(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def date_resamples(day,y):
    """枚举 8 日有放回抽取 8 次的全部重数向量，按多项式概率准确加权。
    由于每个正负样本对共享样本，不能把配对次数或训练种子当作独立临床观察。
    """
    dates=np.asarray(day)
    assert sorted(set(day))==list(range(8))
    counts=np.array([np.bincount(a,minlength=8) for a in combinations_with_replacement(range(8),8)])
    masses=np.array([factorial(8)//prod(factorial(int(v)) for v in row) for row in counts])
    assert len(counts)==6435 and masses.sum()==8**8
    def weight(c):
        mult=c[:,dates]
        m=(mult[:,y,None]*mult[:,None,~y]).reshape(len(c),-1)
        ok=m.sum(axis=1)>0
        return m[ok]/m[ok].sum(axis=1)[:,None],ok
    boot,ok=weight(counts)
    leave,valid=weight(1-np.eye(8,dtype=int))
    assert valid.all()
    def estimate(avg):
        """对每个样本对的跨种子均值配对重抽，不在重抽中拟合或调参。"""
        vals=boot@avg
        idx=np.argsort(vals)
        prob=masses[ok][idx]
        ci=vals[idx][np.searchsorted(np.cumsum(prob),np.array([.025,.975])*sum(prob))]
        loo=leave@avg
        return dict(lo=float(ci[0]),hi=float(ci[1]),loo_min=float(min(loo)),loo_max=float(max(loo)))
    return estimate
def sample_scores(arm,den,y):
    """整数计数用交叉乘积精确处理并列，平均概率直接用浮点数比较，均允许同分。"""
    k=np.asarray(arm['positive'],dtype=np.int64)
    q=np.asarray(arm['mean_prob'])
    assert np.all((k>=0)&(k<=den)) and np.all((q>=0)&(q<=1))
    d=k[y,None]*den[None,~y]-den[y,None]*k[None,~y]
    alternative=q[y,None]-q[None,~y]
    return np.stack([((np.sign(gap)+1)*.5).ravel() for gap in (d,alternative)])
def reached(values):
    """只在第二个连续达标的检查点确认，不在两相邻检查点间插值。"""
    return next((STEPS[i] for i in range(1,len(STEPS)) if min(values[i-1:i+1])>=.90),None)
#endregion

#region 单条记录审计与纵向指标
def check(rows):
    """每个种子在同一仪器的所有档保持相同的头初值、随机底座初值与固定验证子集。"""
    assert len({r['plan'] for r in rows})==1 and rows[0]['plan']==frac_key(ROOT/'protocols'/'main.md')
    assert len({r['checkpoint'] for r in rows})==len({r['train_code'] for r in rows})==1
    # 归档保留实际使用的训练核心源文件，按记录内的摘要逐字节验证。
    assert rows[0]['train_code']==frac_key(BASE/'algorithms'/'training'/'paired_full.py')
    assert len({r['watch_hash'] for r in rows})==1
    assert len({r['fit_hash'] for r in rows})==len(rows)
    for seed in {r['seed'] for r in rows}:
        assert len({(r['head_hash'],r['random_hash']) for r in rows if r['seed']==seed})==1
    for r in rows:
        assert r['bs']==min(r['b']*2,64)
        assert all(r[g]==rows[0][g] for g in ('y','days','counts','nval','nfit_pool'))
        for tag in TAGS:
            a=r[tag]
            assert a['steps']==len(a['batch_bce'])==96
            assert a['gradient_encoder']==a['changed_encoder']==a['tensors']==174
            assert a['changed_head']==2 and a['parameters']==28999936
            assert [v['step'] for v in a['curve']]==STEPS and a.get('restart_first_step_delta',0)<1e-5
def pair_metrics(r,y,den,curves,details):
    """指标按组分别保留，避免将训练批次损失与验证性能混在一起。"""
    scores=[]
    for tag in TAGS:
        a=r[tag]
        index=dict(device=r['cohort'],seed=r['seed'],b=r['b'],arm=tag)
        for p in a['curve']:
            curves.append(dict(**index,**p))
        z=np.array([p['auc'] for p in a['curve']])
        ce=np.array([p['bce'] for p in a['curve']])
        assert np.all(np.isfinite(z)) and np.all(np.isfinite(ce))
        sv=sample_scores(a,den,y)
        scores.append(sv)
        metrics=dict(**index,initial=z[0],early=z[1:6].mean(),first_confirmed=reached(z),
                     final_watch=z[-1],last_range=np.ptp(z[-3:]),early_bce=ce[1:6].mean(),
                     final_val=a['val_auc'],final_bce=a['val_bce'],auc=sv[0].mean(),soft_auc=sv[1].mean(),
                     tie_frac=float((sv[0]==.5).mean()),all_tie=int(np.all(sv[0]==.5)),
                     changed=a['changed_encoder'],nonzero_grad=a['gradient_encoder'],
                     l2=a['weight_change_l2'],duration=a['curve'][-1]['seconds'])
        details.append(metrics)
    return np.array(scores)
#endregion

#region 分层统计。段内等权，不将观察期未达标的拟合删除或计作第 96 步达标。
def summarize(key,name,ids,records):
    """记录固定终点评价、同时达标的配对统计以及各组单独达标比例。"""
    out=dict(device=key,group=name)
    compare=[(records[(s,b,'pre')],records[(s,b,'random')]) for s in SEEDS for b in ids]
    pairs=[(a['first_confirmed'],b['first_confirmed']) for a,b in compare]
    out['n']=len(pairs)
    for j,tag in enumerate(TAGS):
        runs=[ab[j] for ab in compare]
        hit=[x['first_confirmed'] for x in runs if x['first_confirmed'] is not None]
        out[f'{tag}_hit']=len(hit)
        out[f'{tag}_median_hit']=float(np.median(hit)) if hit else None
        for field in ('initial','early','final_val','early_bce','final_bce','last_range','tie_frac','all_tie'):
            out[f'{tag}_{field}']=np.mean([x[field] for x in runs])
    joint=[(a,b) for a,b in pairs if a is not None and b is not None]
    out.update(both=len(joint),pre_first=sum(a<b for a,b in joint),same=sum(a==b for a,b in joint),
               random_first=sum(a>b for a,b in joint),pre_only=sum(a is not None and b is None for a,b in pairs),
               random_only=sum(a is None and b is not None for a,b in pairs),
               neither=sum(a is None and b is None for a,b in pairs),
               paired_step_median=float(np.median([a-b for a,b in joint])) if joint else None)
    return out
def main():
    curves,details,metrics,estimates,seed_results=[],[],[],[],[]
    for key in ('6015','6026'):
        indexed=read_records(key,'main')
        rows=[indexed[s,b] for s,b in product(SEEDS,BUDGETS)]
        check(rows)
        y=np.array(rows[0]['y'],bool)
        den=np.array(rows[0]['counts'])
        evaluate=date_resamples(rows[0]['days'],y)
        # 同日标记由上一版归档独立核对。仅用于事后敏感性分析，不改变主要评价队列。
        verification=json.loads((ROOT/'audit'/'inputs.json').read_bytes())[key]
        assert rows[0]['checkpoint']==verification['checkpoint']
        assert all(verification['fit_hash'][f"{r['seed']}_{r['b']}"]==r['fit_hash'] for r in rows)
        assert int(den.sum())==verification['eligible_cells']
        shared=np.array(verification['same_day'],bool)
        ok=((~shared[y,None]) & (~shared[None,~y])).reshape(-1)
        values={(r['seed'],r['b']):pair_metrics(r,y,den,curves,details) for r in rows}
        records={(r['seed'],r['b'],r['arm']):r for r in details if r['device']==key}
        aggs={}
        for group,ids in [(str(b),[b]) for b in BUDGETS]+list(GROUPS.items()):
            # 输出维度依次为种子、预训练/随机、硬阈值/均值、同批样本对。
            v=np.stack([np.mean([values[s,b] for b in ids],axis=0) for s in SEEDS])
            aggs[group]=v
            metrics.append(summarize(key,group,ids,records))
        # 低段与高段的差异采用相同样本、相同种子和日期权重。
        aggs['低减高']=aggs['低标注']-aggs['高标注']
        for group,v in aggs.items():
            for m,method in enumerate(('fraction','mean_probability')):
                arms=v[:,:,m,:]
                diff=arms[:,0]-arms[:,1]
                seed_gap=diff.mean(axis=-1)
                estimates.append(dict(device=key,group=group,method=method,pre=arms[:,0].mean(),
                        random=arms[:,1].mean(),delta=diff.mean(),**evaluate(diff.mean(axis=0)),
                        nonoverlap_delta=diff[:,ok].mean(),nonoverlap_n=int((~shared).sum()),
                        win=int(sum(seed_gap>1e-12)),tie=int(sum(abs(seed_gap)<=1e-12)),loss=int(sum(seed_gap< -1e-12)),
                        seed_min=seed_gap.min(),seed_max=seed_gap.max()))
                for i,s in enumerate(SEEDS):
                    seed_results.append(dict(device=key,group=group,method=method,seed=s,
                                  pre=arms[i,0].mean(),random=arms[i,1].mean(),delta=seed_gap[i]))
    for file,records in [('validation_curves.csv',curves),('all_runs.csv',details),('learning.csv',metrics),
                         ('paired_auc.csv',estimates),('by_seed.csv',seed_results)]:
        dump(file,records)
    print('核验通过。共',len(details),'次拟合，',len(curves),'个验证检查点。')
#endregion
if __name__=='__main__':
    main()
