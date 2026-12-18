"""对已有数值归档进行端到端配对测试，比较任一方均不冻结时的学习曲线与样本评价。
一、复用研究检查点和原有拟合索引，生成每对完全相同的批次和分类头初值。
二、在独立的显卡进程中更新整个编码器与输出层。每次重置所有模型和优化器状态。
三、记录验证轨迹及最终去标识样本得分，逐张量核验参数更新，不导出模型或改变生产服务。
"""
#region 依赖和固定实验设置
from pathlib import Path
import argparse, hashlib, json, time, os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prepare import ROOT, CACHE, SHA, adapter, archive, SEEDS, BUDGETS
from transfer_band_pooling import load_documented_training
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
STEPS=[0,1,2,4,8,16,24,32,48,64,80,96]
OUT=ROOT/'配对记录'
OUT.mkdir(exist_ok=True)
def digest(x):
    """记录输入和参数的字节摘要，供事后核对配对身份。"""
    return hashlib.sha256(x).hexdigest()
def state_key(params):
    """对模型的初始张量按顺序生成不可逆摘要。"""
    h=hashlib.sha256()
    for value in params:
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def build_arch(config):
    """与前一稿使用同一架构。线性输出层由两组共用同一个初始状态。"""
    from raman_foundation.model import RamanTransformer1D
    return nn.Sequential(RamanTransformer1D(**config), nn.Linear(config['embed_dim'],1))
#endregion

#region 固定计算图复用。图只缓存运算安排，权重、梯度和优化器的一阶二阶矩均参与每步更新。
class Runner:
    def __init__(self, config, bs, gpu):
        self.gpu=gpu
        self.net=build_arch(config).to(gpu).train().requires_grad_(True)
        self.params=list(self.net.parameters())
        self.opt=torch.optim.AdamW(self.params,lr=1e-4,weight_decay=.01,capturable=True,fused=True)
        self.x=torch.randn(bs,2,2048,device=gpu)
        self.y=torch.zeros(bs,device=gpu)
        assert len(self.params)==176 and all(w.requires_grad for w in self.params)
        # 在临时的随机数上为优化器分配缓冲。此处状态会在每次正式拟合前清空。
        stream=torch.cuda.Stream(device=gpu)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.iterate()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.loss=self.iterate()
        self.graph.replay()
        torch.cuda.synchronize()
        assert all(w.grad is not None for w in self.params)
        assert all('step' in self.opt.state[w] for w in self.params)

    def iterate(self):
        """每次从零梯度开始计算，整网梯度参与裁剪和优化器更新。"""
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            score=self.net(self.x).flatten().float()
            err=F.binary_cross_entropy_with_logits(score,self.y)
        err.backward()
        nn.utils.clip_grad_norm_(self.params,1.0)
        self.opt.step()
        return err.detach()

    @torch.no_grad()
    def reset(self,initial,head,seed):
        """不替换张量对象，按原地址加载起始值并把所有优化统计量归零。"""
        self.net[0].load_state_dict(initial,strict=True)
        self.net[1].load_state_dict(head,strict=True)
        self.net.train()
        for w in self.params:
            for state in self.opt.state[w].values():state.zero_()
        torch.cuda.manual_seed(seed)
        return [w.detach().clone() for w in self.params]

    @torch.no_grad()
    def infer(self,values):
        """只在打分时临时关闭随机失活，返回后恢复训练状态。此处不做任何参数更新。"""
        self.net.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=torch.cat([self.net[0](block).float() for block in values.split(256)])
        z=self.net[1](result).flatten().float()
        self.net.train()
        return z

    def fit(self,init,head,seed,sequence,features,labels,watch,val,test,counts):
        """按同一序列执行固定步数，轨迹指标不用于停止训练或选择模型。"""
        before=self.reset(init,head,seed)
        watched,targets=features[watch],labels[watch]
        train_loss=[]
        curve=[]
        torch.cuda.synchronize()
        start=time.perf_counter()
        for step in range(STEPS[-1]+1):
            if step:
                self.x.copy_(features[sequence[step-1]])
                self.y.copy_(labels[sequence[step-1]])
                self.graph.replay()
                train_loss.append(self.loss.clone())
            if step in STEPS:
                z=self.infer(watched)
                auc=roc_auc_score(targets.cpu().numpy(),z.cpu().numpy())
                ce=F.binary_cross_entropy_with_logits(z,targets).item()
                curve.append(dict(step=step,auc=float(auc),bce=ce,seconds=time.perf_counter()-start))
        # 审计每个参数累计的优化步数、梯度有限性与相对于初始值的改变量。
        updates=torch.stack([self.opt.state[p]['step'] for p in self.params]).cpu().tolist()
        assert min(updates)==max(updates)==STEPS[-1],updates[:4]
        diffs=torch.stack([(p.detach()-w).norm() for p,w in zip(self.params,before)]).cpu().numpy()
        moments=torch.stack([self.opt.state[p]['exp_avg_sq'].amax() for p in self.params]).cpu().numpy()
        assert np.isfinite(diffs).all() and (diffs>0).all(), np.where(diffs==0)
        assert np.isfinite(moments).all() and (moments>0).all(), np.where(moments==0)
        losses=torch.stack(train_loss).cpu().tolist()
        assert np.isfinite(losses).all()
        # 全部历史评价记录只在统一终点读取一次。每份样本的分母按实际可用记录固定。
        full=self.infer(features[val])
        validation=roc_auc_score(labels[val].cpu().numpy(),full.cpu().numpy())
        vloss=F.binary_cross_entropy_with_logits(full,labels[val]).item()
        pred=self.infer(test).sigmoid().cpu().numpy().astype('float64')
        assert np.isfinite(pred).all()
        chunks=np.split(pred,np.cumsum(counts)[:-1])
        positives=[int(np.count_nonzero(a>=.5)) for a in chunks]
        avg=[float(a.mean()) for a in chunks]
        return dict(steps=STEPS[-1],tensors=len(diffs)-2,changed_encoder=int((diffs[:-2]>0).sum()),
                    gradient_encoder=int((moments[:-2]>0).sum()),changed_head=int((diffs[-2:]>0).sum()),
                    parameters=sum(v.numel() for v in self.net[0].parameters()),
                    weight_change_l2=float(np.linalg.norm(diffs[:-2])),curve=curve,batch_bce=losses,
                    val_auc=float(validation),val_bce=vloss,positive=positives,mean_prob=avg)
#endregion

#region 调度与配对审计
def test(args):
    """每个工作进程只写其负责的种子。任何不完整配对均不成为可汇总的结果。"""
    torch.cuda.set_device(args.gpu)
    device=torch.device('cuda',args.gpu)
    _,align,_=adapter.make_preprocessor(adapter.MODEL_PROJECT)
    pre,config,report=load_documented_training(archive.DEFAULT_CHECKPOINT,align)
    assert report['sha256']==SHA
    print('原检查点',SHA,report['step'],config,flush=True)
    del report
    rt={}
    spec_hash=digest((ROOT/'测试方案.md').read_bytes())
    for cohort in args.data:
        path=CACHE/f'{cohort}.npz'
        while not path.is_file():
            print('正在等待输入归档',cohort,flush=True)
            time.sleep(10)
        with np.load(path,allow_pickle=False) as raw:
            ds={k:raw[k] for k in raw.files}
        y=ds['y']
        val=ds['val']
        rng=np.random.default_rng(20261218)
        watch=np.concatenate([rng.choice(val[y[val]==i],128,replace=False) for i in (0,1)])
        X=torch.as_tensor(ds['x'],dtype=torch.float32,device=device)
        Y=torch.as_tensor(y,dtype=torch.float32,device=device)
        test_x=torch.as_tensor(ds['test'],dtype=torch.float32,device=device)
        # 交替不同预算的计算顺序，训练顺序不影响任何配对初始值。
        for seed in args.seeds:
            torch.manual_seed(seed)
            net=build_arch(config)
            fresh=net[0].state_dict()
            head=net[1].state_dict()
            head_key=state_key(head.values())
            fresh_key=state_key(fresh.values())
            for b in args.budgets:
                file=OUT/f'{cohort}_{seed}_{b}.json'
                if file.exists():
                    existing=json.loads(file.read_bytes())
                    assert existing['plan']==spec_hash and existing['checkpoint']==SHA
                    continue
                t0=time.perf_counter()
                selected=ds[f'idx_{seed}_{b}']
                bs=min(len(selected),64)
                # 逐轮独立洗牌，将尾批留给紧接着的下一轮，不丢弃抽样池内的细胞。
                r=np.random.default_rng(seed)
                total=bs*STEPS[-1]
                order=np.concatenate([r.permutation(selected) for _ in range((total+len(selected)-1)//len(selected))])[:total]
                seq=torch.as_tensor(order.reshape(-1,bs),device=device)
                assert not set(order)&set(val) and set(order)==set(selected)
                if bs not in rt:
                    rt[bs]=Runner(config,bs,device)
                record=dict(cohort=cohort,seed=seed,b=b,bs=bs,plan=spec_hash,checkpoint=SHA,
                    train_code=digest(Path(__file__).read_bytes()),gpu=str(torch.cuda.get_device_name(args.gpu)),
                    torch=str(torch.__version__),fit_hash=digest(selected.tobytes()),watch_hash=digest(watch.tobytes()),
                    order_hash=digest(order.tobytes()),random_hash=fresh_key,head_hash=head_key,
                    nval=len(val),nfit_pool=len(ds['fit']),counts=ds['counts'].tolist(),
                    y=ds['target'].tolist(),days=ds['day'].tolist())
                arms=[('pre',pre),('random',fresh)]
                for tag,initial in (arms if seed%2==0 else arms[::-1]):
                    record[tag]=rt[bs].fit(initial,head,seed,seq,X,Y,watch,val,test_x,ds['counts'])
                    # 重新装入同一套初值并复跑首步，排查计算图是否残留上一轮 Adam 状态或随机序列。
                    if seed in (42,43) and b in (5,50):
                        runner=rt[bs]
                        runner.reset(initial,head,seed)
                        runner.x.copy_(X[seq[0]])
                        runner.y.copy_(Y[seq[0]])
                        runner.graph.replay()
                        delta=abs(float(runner.loss)-record[tag]['batch_bce'][0])
                        assert delta<1e-5,delta
                        record[tag]['restart_first_step_delta']=delta
                tmp=file.with_suffix('.tmp')
                tmp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding='utf-8')
                os.replace(tmp,file)
                print(cohort,seed,b,'两组均已更新',round(time.perf_counter()-t0,2),'秒',flush=True)
#endregion
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',type=int,required=True)
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    ap.add_argument('--data',nargs='+',default=['6015','6026'])
    ap.add_argument('--budgets',nargs='+',type=int,default=BUDGETS)
    with threadpool_limits(1):
        test(ap.parse_args())
