"""在两台仪器原来最早的三个种子上延长最高标注量的全参数观察，检查短训练窗口影响。
整个程序复用主分析的模型、抽样、优化与评价代码。只改更新上限与验证记录点。
在独立目录输出，不改变主分析也不复用任意未经核对的训练状态。
"""
#region 独立运行 384 步，采用相同的随机流和原始研究种子
import argparse, json, hashlib, time
import numpy as np
from threadpoolctl import threadpool_limits
import paired_full as main
from pathlib import Path

def extend(gpu,cohort):
    """保留主设置，额外每 32 步观察一次验证集，最后统一读一次评价样本。"""
    primary=main.OUT
    main.OUT=main.ROOT/'延长记录'
    main.OUT.mkdir(exist_ok=True)
    main.STEPS=list(main.STEPS)+list(range(128,385,32))
    seeds=[42,43,44]
    args=argparse.Namespace(gpu=gpu,data=[cohort],seeds=seeds,budgets=[1000])
    main.test(args)
    # 复核首段。所有差异均写到独立报告中，以便识别跨设备非确定性。
    checks=[]
    for seed in seeds:
        name=f'{cohort}_{seed}_1000.json'
        short=json.loads((primary/name).read_bytes())
        long=json.loads((main.OUT/name).read_bytes())
        for k in ('checkpoint','fit_hash','counts','y','days','random_hash','head_hash','watch_hash','bs'):
            assert short[k]==long[k],k
        for arm in ('pre','random'):
            first=short[arm]
            second=long[arm]
            assert second['steps']==384 and second['changed_encoder']==second['gradient_encoder']==174
            diff=np.max(np.abs(np.array(first['batch_bce'])-second['batch_bce'][:96]))
            delta=max(abs(r['auc']-s['auc']) for r,s in zip(first['curve'],second['curve']))
            checks.append(dict(device=cohort,seed=seed,arm=arm,max_loss_gap=float(diff),max_auc_gap=float(delta)))
    audit=dict(plan=main.digest((main.ROOT/'延长观察.md').read_bytes()),checks=checks)
    (main.ROOT/f'{cohort}_延长核查.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(audit)
#endregion
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',type=int,required=True)
    ap.add_argument('--cohort',choices=['6015','6026'],required=True)
    with threadpool_limits(1):
        args=ap.parse_args()
        extend(args.gpu,args.cohort)
