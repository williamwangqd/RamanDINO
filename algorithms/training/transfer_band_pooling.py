"""提取原有教师主干加载逻辑，复核输入配置、模型尺寸与参数有限性。
公开版省去与配对任务无关的其他实验及原始语料路径。"""
#region 加载历史检查点
import hashlib
import torch

def load_documented_training(path, alignment):
    """只取历史教师的主干参数，核对真实训练配置、权重有限性及其与对齐输入的兼容性。"""
    from raman_foundation.model import RamanTransformer1D

    # 只接受记录中核验过的教师文件。校验前不反序列化任何权重。
    from prepare import SHA, require_private_files, model_options
    require_private_files()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != SHA:
        raise ValueError('所提供的教师权重与论文记录的指纹不一致')
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    assert all(config["data"][key] == value for key, value in alignment.items())
    names = (
        "patch_size", "embed_dim", "depth", "num_heads", "mlp_ratio", "dropout",
        "drop_path_rate", "layer_scale_init", "num_register_tokens", "pos_embed_type",
        "rope_base", "ffn_layer", "qkv_bias", "proj_bias", "ffn_bias",
    )
    args = {field: config["model"][field] for field in names}
    args.update(length=alignment["length"], in_chans=2)
    if args != model_options():
        raise ValueError('检查点与已核对的编码器配置不一致')
    pretrained = {
        key.removeprefix("backbone."): tensor
        for key, tensor in checkpoint["teacher"].items()
        if key.startswith("backbone.")
    }
    assert len(pretrained) == 174 and all(torch.isfinite(t).all() for t in pretrained.values())
    reference = RamanTransformer1D(**args)
    assert {k: v.shape for k, v in reference.named_parameters()} == {
        k: v.shape for k, v in pretrained.items()
    }
    # 报告只返回主脚本需要的摘要与配置，排除私有工程中的绝对路径。
    report = dict(sha256=digest, step=checkpoint["step"], model_parameters=args)
    return pretrained, args, report
#endregion
