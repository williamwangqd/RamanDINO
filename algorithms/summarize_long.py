"""汇总延长观察，逐项对齐相同的三对种子在 96 与 384 步时的验证及历史样本表现。
另给出逐种子和各验证检查点结果，避免使用不同种子的摘要估计训练时间效应。
"""
#region 读取双方记录并逐组做配对核验
from summarize import ROOT, read_records, TAGS, dump, sample_scores, frac_key
import numpy as np
import json

def main():
    """输出纵向记录，首达标使用相邻两个观测点中较晚者。"""
    pairs=[]
    curves=[]
    for key in ('6015','6026'):
        audit=json.loads((ROOT/'audit'/f'extended_{key}.json').read_bytes())
        assert audit['plan']==frac_key(ROOT/'protocols'/'extended.md')
        base=read_records(key,'main')
        extended=read_records(key,'extended')
        for seed in (42,43,44):
            short=base[seed,1000]
            new=extended[seed,1000]
            assert new['plan']==short['plan'] and new['train_code']==short['train_code']
            for field in ('fit_hash','checkpoint','head_hash','random_hash','watch_hash','y','days','counts','bs'):
                assert short[field]==new[field]
            den=np.asarray(new['counts'])
            y=np.asarray(new['y'],bool)
            for arm in TAGS:
                x,z=short[arm],new[arm]
                assert z['steps']==384 and z['gradient_encoder']==z['changed_encoder']==174 and z['changed_head']==2
                assert len(z['batch_bce'])==384
                gap=float(np.max(np.abs(np.array(x['batch_bce'])-z['batch_bce'][:96])))
                # 各组在重跑时需重复主实验的前十二个验证检查点，包括第零步。
                assert gap==0 and all(p['auc']==q['auc'] for p,q in zip(x['curve'],z['curve'][:12]))
                assert len(z['curve'])==21 and z['curve'][-1]['step']==384
                assert [p['step'] for p in x['curve']]==[p['step'] for p in z['curve'][:12]]
                stamp=dict(device=key,seed=seed,arm=arm)
                curves.extend([dict(**stamp,**pt) for pt in z['curve']])
                first=next((b['step'] for a,b in zip(z['curve'],z['curve'][1:]) if min(a['auc'],b['auc'])>=.9),None)
                result=dict(**stamp,first_confirmed=first,repeat_loss_gap=gap)
                # 重新计算各终点，不以训练或验证曲线中的最优点替代统一终点。
                for stage in [x,z]:
                    suffix=str(stage['steps'])
                    main_auc,alt_auc=sample_scores(stage,den,y).mean(axis=1)
                    result['val_'+suffix]=stage['val_auc']
                    result['val_bce_'+suffix]=stage['val_bce']
                    result['sample_'+suffix]=main_auc
                    result['soft_'+suffix]=alt_auc
                    result['last_range_'+suffix]=np.ptp([a['auc'] for a in stage['curve'][-3:]])
                pairs.append(result)
    dump('long_runs.csv',pairs)
    dump('long_curves.csv',curves)
    print('追加复核完毕',len(pairs),'次，前96步损失最大偏差',max(p['repeat_loss_gap'] for p in pairs))
#endregion
if __name__=='__main__':
    main()
