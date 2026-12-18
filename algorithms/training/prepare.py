"""用于阅读和核对原配对脚本的公开版输入接口。

1. 保留原始配对训练脚本使用的名称、抽样范围、原教师摘要和输入网格。
2. 将本地项目的配置读取改为独立 JSON，将运行产物隔离到仓库的 outputs/training。
3. 只支持作者已有的、经授权使用的数值归档。输入缺失时在读取教师文件前报错。
原始的输入准备代码保留在 archive/prepare.py，公开复算不需要本模块。
"""
#region 位置、历史配置与配对范围
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
CACHE = BASE / 'private'
ROOT = BASE / 'outputs' / 'training'
BUDGETS = [5, 10, 20, 50, 100, 250, 500, 1000]
SEEDS = list(range(42, 52))
SHA = 'a9fdd168b2a2ec786866167642faf7a904d3af1fc369c9573c34d810d30961bc'


def model_options():
    """从历史检查点配置选取编码器字段，不把预训练投影头配置传给编码器。"""
    config = json.loads((HERE / 'pretraining.json').read_bytes())
    args = {k: v for k, v in config['model'].items() if k != 'out_dim' and not k.startswith('head_')}
    args.update(length=config['data']['length'], in_chans=2)
    return args
#endregion


#region 只在调用历史训练核心时加载输入，避免误将公开评分充当可训练光谱
def make_preprocessor(project):
    """恢复与原输入映射一致的预处理参数，不搜索用户目录或调用线上服务。"""
    from raman_foundation.data import RamanPreprocessor
    raw = (project / 'pretraining.json').read_bytes()
    cfg = json.loads(raw)['data']
    fields = ('grid_min', 'grid_max', 'length', 'min_points', 'min_coverage', 'use_coverage_channel')
    options = {k: cfg[k] for k in fields}
    return RamanPreprocessor(**options), options, hashlib.sha256(raw).hexdigest()


def require_private_files():
    """原始训练核心会等待本地输入生成。独立仓库不启动生成任务，故在此一次检查完整输入。"""
    paths = [archive.DEFAULT_CHECKPOINT, CACHE / '6015.npz', CACHE / '6026.npz']
    absent = [p.name for p in paths if not p.is_file()]
    if absent:
        raise FileNotFoundError('重新拟合需要另行授权的文件 ' + ', '.join(absent)
                                + '。复算论文结果请使用 algorithms/reproduce.py。')


# 保持原始 paired_full.py 中的两个导入接口，避免改写训练核心或其 SHA-256。
adapter = SimpleNamespace(MODEL_PROJECT=HERE, make_preprocessor=make_preprocessor)
archive = SimpleNamespace(DEFAULT_CHECKPOINT=CACHE / 'teacher.pt')


def prepare_protocols():
    """保留配对脚本读取的原始中文文件名，工作副本的字节必须和公开方案一致。"""
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, target in [('main.md', '测试方案.md'), ('extended.md', '延长观察.md')]:
        buf = (BASE / 'data' / 'protocols' / name).read_bytes()
        out = ROOT / target
        if out.exists() and out.read_bytes() != buf:
            raise ValueError(f'输出目录存在另一版方案 {target}')
        if not out.exists():
            out.write_bytes(buf)


# 原训练入口在导入阶段即创建其输出子目录，必须先创建上级目录。
# 只读的模型检查和公共统计复算均不导入已归档的训练入口。
if 'paired_full' in sys.modules or Path(sys.argv[0]).name == 'paired_full.py':
    prepare_protocols()
#endregion
