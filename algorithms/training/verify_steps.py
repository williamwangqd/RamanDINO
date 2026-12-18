"""验证静态 CUDA 训练图与常规 PyTorch 训练循环的一致性，独立于正式评价。
结构：读入 6015 的已归档抽样索引；用常规动态图核对两种初始化的首批与前几步损失，
再按同一随机数流重新载入图进行交叉检查。输出只包含误差、步数及核查结论，不写任何权重。
"""
#region 使用本项目已有的比较设置读取同一数据
from paired_full import *
def evaluate():
    torch.cuda.set_device(1)
    target=torch.device('cuda',1)
    _,align,_=adapter.make_preprocessor(adapter.MODEL_PROJECT)
    pre,config,report=load_documented_training(archive.DEFAULT_CHECKPOINT,align)
    assert report['sha256']==SHA
    del report
    audit=[]
    with np.load(CACHE/'6015.npz') as ds:
        features=torch.tensor(ds['x'],device=target)
        labels=torch.tensor(ds['y'],device=target,dtype=torch.float32)
        # 五个拟合细胞档与五十个细胞档分别覆盖全量批次和需要洗牌的批次。
        for b in (5,50):
            seed=42
            record=json.loads((OUT/f'6015_{seed}_{b}.json').read_bytes())
            idx=ds[f'idx_{seed}_{b}']
            bs=record['bs']
            rng=np.random.default_rng(seed)
            order=np.concatenate([rng.permutation(idx) for _ in range((96*bs+len(idx)-1)//len(idx))])[:96*bs]
            assert digest(order.tobytes())==record['order_hash']
            batches=torch.tensor(order.reshape(96,bs),device=target)
            torch.manual_seed(seed)
            fresh=build_arch(config)
            assert state_key(fresh[0].state_dict().values())==record['random_hash']
            assert state_key(fresh[1].state_dict().values())==record['head_hash']
            runner=Runner(config,bs,target)
            for key,weights in [('pre',pre),('random',fresh[0].state_dict())]:
                # 正式训练图基于相同输入，先检查重新运行是否可重建这八次更新的损失。
                runner.reset(weights,fresh[1].state_dict(),seed)
                replay=[]
                for ids in batches[:8]:
                    runner.x.copy_(features[ids])
                    runner.y.copy_(labels[ids])
                    runner.graph.replay()
                    replay.append(runner.loss.item())
                # 新建、未复用的模型与全新优化器，直接调用前向、反向和优化器更新。
                eager=build_arch(config)
                eager[0].load_state_dict(weights)
                eager[1].load_state_dict(fresh[1].state_dict())
                eager.to(target).train()
                opt=torch.optim.AdamW(eager.parameters(),lr=.0001,weight_decay=.01,fused=True,capturable=True)
                torch.cuda.manual_seed(seed)
                losses=[]
                for ids in batches[:8]:
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits=eager(features[ids]).flatten().float()
                        loss=F.binary_cross_entropy_with_logits(logits,labels[ids])
                    loss.backward()
                    nn.utils.clip_grad_norm_(eager.parameters(),1.)
                    opt.step()
                    losses.append(loss.item())
                ref=np.array(record[key]['batch_bce'][:8])
                difference=torch.stack([(a-b).abs().max() for a,b in zip(eager.parameters(),runner.params)]).max()
                entry=dict(device='6015',seed=seed,b=b,arm=key,steps=8,repeat_max_loss_gap=float(max(abs(ref-replay))),
                           eager_max_loss_gap=float(max(abs(ref-losses))),max_weight_gap=difference.item())
                print(entry,flush=True)
                audit.append(entry)
    (ROOT/'训练一致性核查.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
#endregion
if __name__=='__main__':
    with threadpool_limits(1):
        evaluate()
