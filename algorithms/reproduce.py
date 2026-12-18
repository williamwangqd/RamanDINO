"""从归档配对评分复算 RamanDINO 论文两项主要发现与支撑表，可选重绘三幅结果图。

结构说明
1. 校验归档指纹，调用主分析及延长观察。
2. 把嵌套评分导出为长表，生成表1和摘要两个比较的汇总数据。
3. 按表头、行序和数值与原始发表材料逐项比较。所有重算结果写到 outputs。
"""
#region 一、基础环境、文件入口和完整性检查
import argparse
import csv
import hashlib
import json
import math
from statistics import median

import summarize as main_study
import summarize_long as extension
from summarize import BASE, ROOT, OUT, TAGS, dump, read_records


def verify_inputs():
    """核对历史数据和原训练核心。允许用户编辑复算工具本身，不强制算法副本与发布初版相同。"""
    manifest = BASE / 'SHA256SUMS.txt'
    checked = set()
    for line in manifest.read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        if not (name.startswith('data/') or name == 'algorithms/training/paired_full.py'):
            continue
        file = (BASE / name).resolve()
        if not file.is_relative_to(BASE) or name in checked:
            raise ValueError(f'清单路径异常 {name}')
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f'归档文件丢失或被修改 {name}')
        checked.add(name)
    # 同步核对文件集合，防止遗漏某台仪器、某个观察期或一张基准表。
    required = {p.relative_to(BASE).as_posix() for p in ROOT.rglob('*')
                if p.suffix in ('.csv', '.jsonl', '.json', '.png', '.pdf', '.md')}
    required.add('algorithms/training/paired_full.py')
    if checked != required:
        raise ValueError(f'清单与数据目录不匹配 {sorted(required ^ checked)}')


def read_table(path):
    """统一处理原统计表的 UTF-8 BOM 和未达标的空值。"""
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))
#endregion


#region 二、逐样本长表、队列规模和两项主要发现
def export_scores():
    """只导出匿名样本槽位。在同一仪器内，槽位编号在所有标注量和随机种子中保持一致。"""
    scores, cohorts = [], []
    audit = json.loads((ROOT / 'audit' / 'inputs.json').read_bytes())
    for device in ('6015', '6026'):
        primary = read_records(device, 'main')
        extra = read_records(device, 'extended')
        ref = primary[42, 5]
        # 表1的拟合池和验证区是细胞数。历史评价按样本数报告，加标与未加标分开统计。
        cohorts.append(dict(device=device, fitting_pool=ref['nfit_pool'], validation=ref['nval'],
                            samples=len(ref['y']), spiked=sum(ref['y']), unspiked=ref['y'].count(0),
                            eligible_cells=sum(ref['counts']), acquisition_days=len(set(ref['days'])),
                            excluded_cells=audit[device]['all_cells'] - sum(ref['counts'])))
        for phase, records in [('main', primary), ('extended', extra)]:
            for (seed, b), pair in sorted(records.items()):
                assert all(pair[key] == ref[key] for key in ('counts', 'days', 'y'))
                for tag in TAGS:
                    arm = pair[tag]
                    columns = (pair['days'], pair['y'], pair['counts'], arm['positive'], arm['mean_prob'])
                    # 各样本保留整数分子和分母。最终样本 AUC 仍用交叉乘积处理精确并列。
                    for i, (day, y, n, k, avg) in enumerate(zip(*columns, strict=True), 1):
                        scores.append(dict(device=device, phase=phase, seed=seed, b=b,
                                           arm=tag, steps=arm['steps'], sample=f'{device}-S{i:02d}',
                                           day_group=day, spiked=y, eligible=n, positive=k,
                                           fraction=k/n, mean_probability=avg))
    assert len(scores) == (11 + 15) * (80 + 3) * 2
    dump('sample_scores.csv', scores)
    dump('cohorts.csv', cohorts)


def export_findings():
    """两类比较严格分开。样本结果用十个种子，延长观察用原定的三个种子。"""
    endpoints = read_table(OUT / 'paired_auc.csv')
    long_rows = read_table(OUT / 'long_runs.csv')
    findings = []
    for dev in ('6015', '6026'):
        # 少量标注的两个档位等权平均，采用原方案的比例评分。
        low, = [r for r in endpoints if r['device'] == dev and
                r['group'] == '低标注' and r['method'] == 'fraction']
        runs = {(int(r['seed']), r['arm']): r for r in long_rows if r['device'] == dev}
        both = []
        for seed in (42, 43, 44):
            # 缺失的达标步数不能替换为 384，此处仅在两组均确认达标时进入中位数比较。
            p, q = [runs[seed, arm]['first_confirmed'] for arm in TAGS]
            if p and q:
                both.append((int(p), int(q)))
        if len(both) != 3:
            raise ValueError('已存档的延长观察应当含有三个均达标的配对')
        a, b = [median(values) for values in zip(*both)]
        wins = sum(p < q for p, q in both)
        findings.append(dict(device=dev, low_pre_auc=low['pre'], low_random_auc=low['random'],
                             low_delta_auc=low['delta'], low_ci_lo=low['lo'], low_ci_hi=low['hi'],
                             pre_median_steps=a, random_median_steps=b, pre_earlier=wins, paired=len(both)))
        print(f"{dev} | sample AUC {float(low['pre']):.3f} vs {float(low['random']):.3f} "
              f"({float(low['delta']):+.3f}) | median steps {a} vs {b} | earlier {wins}/{len(both)}")
    dump('findings.csv', findings)
#endregion


#region 三、跨运行环境校验、可选绘图和命令行入口
def compare_tables():
    """核查十份重算表。非数值必须逐字相等，数值仅容许跨平台浮点计算产生的微小差异。"""
    expected = sorted((ROOT / 'tables').glob('*.csv'))
    if len(expected) != 10:
        raise ValueError('参考表应为十份')
    for path in expected:
        ref, actual = read_table(path), read_table(OUT / path.name)
        if len(ref) != len(actual) or not ref or list(ref[0]) != list(actual[0]):
            raise ValueError(f'{path.name} 行数或表头不一致')
        for i, (left, right) in enumerate(zip(ref, actual, strict=True), 2):
            for col, value in left.items():
                other = right[col]
                if value == other:
                    continue
                # 文字、空值和计数字段均不做容差替换。
                try:
                    ok = (not value.isdecimal() and
                          math.isclose(float(value), float(other), rel_tol=1e-12, abs_tol=1e-12))
                except (ValueError, TypeError):
                    ok = False
                if not ok:
                    raise ValueError(f'{path.name} 行 {i} 列 {col} 与论文记录不一致')
    print(f'已逐项核对 {len(expected)} 份 CSV。复算结果位于 {OUT}')


def main():
    """默认只依赖 NumPy。只有显式要求绘图时才加载 Matplotlib。"""
    parser = argparse.ArgumentParser(description='Reproduce paired AUC and convergence results.')
    parser.add_argument('--figures', action='store_true', help='Regenerate figures 2 to 4.')
    args = parser.parse_args()
    verify_inputs()
    main_study.main()
    extension.main()
    export_scores()
    export_findings()
    compare_tables()
    if args.figures:
        import figures
        figures.validation()
        figures.endpoint()
        figures.extended()
        print('Figures 2–4:', figures.IMAGES)


if __name__ == '__main__':
    main()
#endregion
