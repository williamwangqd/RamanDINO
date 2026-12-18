"""将本次配对输入与论文十种子档案逐一交叉匹配，导出匿名汇总，防止误用旧部署的不同检查点。
只读访问本地数值矩阵以及归档元数据，既不读写网络权重也不改变训练状态。
"""
#region 依赖与目录
from prepare import old, ROOT, CACHE, SEEDS, BUDGETS, SHA, split_sources
from pathlib import Path
import json, hashlib, csv
import numpy as np
def digest(value):
    """用 SHA-256 将索引顺序及源标识映射成不可逆的摘要。"""
    return hashlib.sha256(value).hexdigest()
#endregion
#region 将每份原评价记录、细胞样本池与上一版材料对应
def examine(device):
    """核对最终拟合谱形分支对应的原始细胞，验证与拟合严格互斥。"""
    active, refs = old.dataset_inputs(device)
    p = old.build_development(device,active)[0]
    source = ROOT.parent/'标注效率复核'/'十种子复核'
    prior=json.loads((source/f'verified_budget_{device}.json').read_bytes())
    assert prior['teacher']==SHA
    book={(row['seed'],row['budget']):row for row in prior['counts']}
    d=np.load(CACHE/f'{device}.npz')
    assert np.array_equal(d['y'],[r['label'] for r in p])
    fit,val,cal=split_sources(p)
    mask=np.array([row['quality_base'] for row in p],bool)
    for name,index in [('fit',fit),('val',val)]:
        assert np.array_equal(d[name],index[mask[index]] if device=='6026' else index)
    with (ROOT.parent/'documented_label_efficiency_cases.csv').open(encoding='utf-8-sig',newline='') as f:
        same={x['ident']:int(x['shares_training_date']=='True') for x in csv.DictReader(f) if x['device']==device}
    # 历史阳性标记直接对照原文件语义，不使用模型得分推断标签。
    actual_labels=[int('不加沙门' not in r['dataset'] and '不+沙门' not in r['dataset']) for r in refs]
    assert np.array_equal(d['target'],actual_labels)
    assert list(d['counts'])==[a['dual_branch_cells' if device=='6026' else 'cells'] for a in refs]
    hashes={}
    for s in SEEDS:
        for b in BUDGETS:
            subset=d[f'idx_{s}_{b}']
            original=book[s,b]['identities'][-2 if device=='6026' else -1]
            current=digest(('\n'.join(p[i]['key'] for i in subset)).encode())
            assert original==current, (s,b)
            assert set(subset).isdisjoint(val) and set(subset).isdisjoint(cal)
            hashes[f'{s}_{b}']=digest(subset.tobytes())
    return dict(cohort=device,matched=len(hashes),checkpoint=SHA,fit_hash=hashes,
                validation=len(d['val']),eligible_cells=sum(map(int,d['counts'])),
                all_cells=sum(x['cells'] for x in refs),same_day=[same[r['ident']] for r in refs])
#endregion
if __name__=='__main__':
    audit={dev:examine(dev) for dev in ('6015','6026')}
    for k,entry in audit.items():
        print(k,{a:v for a,v in entry.items() if a!='fit_hash'})
    (ROOT/'配对核查.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
