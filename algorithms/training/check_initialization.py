"""在 CPU 上重建十个随机编码器与配对线性分类头，并逐一核对全部记录中的初值指纹。

本检查无需原始光谱、教师参数或训练显卡。它独立核查架构和初值，与是否复算出相同的 AUC 分开报告。
"""
#region 一、读取历史记录，按训练时的张量顺序计算字节摘要
import hashlib
import json
from pathlib import Path

import torch
from raman_foundation.model import RamanTransformer1D
from prepare import SEEDS, SHA, model_options


def fingerprint(module):
    """原训练脚本用参数初始字节记录配对身份，不把模型权重写进结果文件。"""
    summary = hashlib.sha256()
    for tensor in module.state_dict().values():
        summary.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return summary.hexdigest()
#endregion


#region 二、重建预训练组和随机组共享的分类头，以及随机组编码器
def main():
    """以主实验使用的 PyTorch 为基准，不同版本的随机数实现可能不同。"""
    data = Path(__file__).resolve().parents[2] / 'data' / 'records'
    records = [json.loads(line) for path in sorted(data.glob('*.jsonl'))
               for line in path.read_bytes().splitlines()]
    if len(records) != 166:
        raise ValueError('应有160条主记录和6条延长记录')
    args = model_options()
    torch.set_num_threads(2)
    checked = 0
    for seed in SEEDS:
        torch.manual_seed(seed)
        # 必须先建立编码器再生成输出头，与 paired_full.py 的 build_arch 保持一致。
        encoder = RamanTransformer1D(**args)
        head = torch.nn.Linear(args['embed_dim'], 1)
        params = list(encoder.parameters())
        if len(params) != 174 or sum(w.numel() for w in params) != 28999936:
            raise ValueError('模型架构与论文不符')
        key = fingerprint(encoder), fingerprint(head)
        for record in records:
            if record['seed'] != seed:
                continue
            if record['checkpoint'] != SHA:
                raise ValueError('教师记录不匹配')
            if key != (record['random_hash'], record['head_hash']):
                raise ValueError(f'种子 {seed} 的初值指纹不符。当前 PyTorch 为 {torch.__version__}，'
                                 f"原始记录使用 {record['torch']}，请核对版本和配置。")
            checked += 1
    if checked != len(records):
        raise ValueError('出现未识别的随机种子')
    print(f'PyTorch {torch.__version__}，{checked} 对记录的随机编码器及分类头指纹与原实验相同。')


if __name__ == '__main__':
    main()
#endregion
