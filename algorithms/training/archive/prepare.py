"""从项目已有的两套历史记录准备离线配对测试，只做原输入恢复、身份校验与原划分复用。
结构包括读取预训练配置、核验评价记录、建立互斥的拟合与验证索引、生成十个种子的嵌套子集。
临时数值矩阵仅在本地临时目录使用，不改网站、原始数据、已有配置与已发布模型。
"""
#region 模块与归档位置
import json, sys, hashlib, tempfile, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import run_ablation as old
import adapter_ablation as adapter
import documented_label_efficiency as archive
from raman_workbench.validation import split_sources
from label_efficiency import fixed_label_subset
CACHE = Path(tempfile.gettempdir()) / 'RamanPairedFull_20261218_v1'
BUDGETS = [5,10,20,50,100,250,500,1000]
SEEDS = list(range(42,52))
SHA = 'a9fdd168b2a2ec786866167642faf7a904d3af1fc369c9573c34d810d30961bc'
#endregion

#region 恢复原稿输入和拟合子集
def prepare(device):
    """使用原有索引，在 6026 上只留给有谱形分支的记录，禁止引用额外指纹头的预测。"""
    CACHE.mkdir(exist_ok=True)
    prep, settings, _ = adapter.make_preprocessor(adapter.MODEL_PROJECT)
    active, refs = old.dataset_inputs(device)
    dev = old.build_development(device, active)
    pure = dev[0]
    fit, val, cal = split_sources(pure)
    quality = np.array([row['quality_base'] for row in pure],bool)
    if device=='6026':
        fit, val, cal = (part[quality[part]] for part in (fit,val,cal))
    y = np.array([row['label'] for row in pure],np.int64)
    days = np.array([r['timestamp'][:8] for r in pure])
    print(device, [np.bincount(y[g]).tolist() for g in (fit,val,cal)],flush=True)
    assert not set(fit)&set(val) and not set(fit)&set(cal) and not set(val)&set(cal)
    audit = json.loads((ROOT.parent/'标注效率复核'/'十种子复核'/f'verified_budget_{device}.json').read_bytes())
    assert audit['teacher']==SHA and audit['version']==active['version']
    gold = audit['records'][0]['cases']
    assert [s['ident'] for s in refs]==[s['ident'] for s in gold]
    # 原来的每份样本只保留一次，评价标签不参与模型训练和模型选择。
    cases = old.prepare_cases(device, active, refs)
    _, data, test = adapter.reconstruct_common_band(active, dev, cases, prep)
    data = data[:len(pure)].copy()
    lengths = []
    ok = []
    for (ident,(_,mask)), item in zip(cases.items(),gold,strict=True):
        assert item['ident']==ident and item['eligible']==len(mask)
        use = mask if device=='6026' else np.ones(len(mask),bool)
        lengths.append(int(use.sum()))
        ok.append(use)
    assert min(lengths)>0
    test = test[np.concatenate(ok)]
    assert np.isfinite(data).all() and np.isfinite(test).all()
    adapter.mask_summary(data)
    adapter.mask_summary(test)
    # 由原稿中刚性给定的种子、每类标注量和日期轮转顺序重建子集。
    subsets = {}
    for seed in SEEDS:
        previous=set()
        for b in BUDGETS:
            idx=fixed_label_subset(fit,y,days,seed,b)
            assert previous.issubset(idx) and np.bincount(y[idx]).tolist()==[b,b]
            assert set(idx).issubset(fit)
            subsets[f'idx_{seed}_{b}']=idx
            previous=set(idx)
    # 使用原稿复算包中的分组核对顺序。临时文件中不保存样本名称。
    refdata=json.loads((ROOT.parent/'标注效率复核'/'十种子复核'/'统计复算'/'scores.json').read_bytes())[device]
    assert [int(a['spiked']) for a in gold]==refdata['y']
    args=dict(x=data,y=y,val=val,fit=fit,counts=np.array(lengths),test=test,
              target=np.array(refdata['y']),day=np.array(refdata['day']),**subsets)
    tmp=CACHE/f'{device}.tmp.npz'
    np.savez(tmp,**args)
    os.replace(tmp,CACHE/f'{device}.npz')
    print(device,'READY',data.shape,len(val),test.shape,lengths)
#endregion
if __name__=='__main__':
    for key in sys.argv[1:]:
        prepare(key)
