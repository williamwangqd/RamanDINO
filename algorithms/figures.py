"""为两组全参数配对实验绘制学习曲线和样本 AUC 图，生成可用于论文的 PNG 和矢量 PDF。
曲线依据原始检查点计算，不拟合或平滑，不将缺失的达标步作零处理。
功能分区：字体与颜色、验证轨迹、终点样本表现和延长观察。
"""
#region 只读输入和图形公共样式
import csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm, ticker
from matplotlib.lines import Line2D
from summarize import BASE, OUT, STEPS, BUDGETS, SEEDS, TAGS
# 自动选择系统已有的中文字体。无中文字库时使用英文，避免图中出现缺失字形。
available={f.name for f in fm.fontManager.ttflist}
families=[f for f in ('Microsoft YaHei','SimHei','Noto Sans CJK SC','Noto Sans CJK JP','Source Han Sans SC','PingFang SC','WenQuanYi Zen Hei') if f in available]
zh=bool(families) and os.getenv('RAMAN_FIGURE_LANG','').lower()!='en'
families=(families if zh else [])+['DejaVu Sans']
def label(cn,en):
    return cn if zh else en
plt.rcParams.update({'font.family':families,
    'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'axes.linewidth':.65,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
COLORS=['#007D7E','#BD5529']
LABELS=label(['预训练初始化','随机初始化'], ['Pretrained', 'Random'])
INK='#132D41'
SUB='#506577'
IMAGES=BASE/'outputs'/'figures'
IMAGES.mkdir(parents=True,exist_ok=True)
def table(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def style(ax,t,ymin,ymax,ylabel,yticks):
    ax.set_title(t,loc='left',fontsize=11.5,color=INK,pad=7,weight='bold')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DCE4EA',lw=.6)
    ax.spines['bottom'].set_color('#A1B5BF')
    ax.tick_params(axis='both',colors=SUB,length=0,pad=4,labelsize=9.5)
    ax.set_ylabel(ylabel,color=SUB,labelpad=5,fontsize=10)
    ax.set_ylim(ymin,ymax)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
def legend(fig):
    handles=[Line2D([0],[0],color=c,ls=ls,marker=m,linewidth=2,ms=5,label=label)
            for c,ls,m,label in zip(COLORS,['-','--'],['o','s'],LABELS)]
    fig.legend(handles=handles,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.012),
               frameon=False,labelcolor=INK,fontsize=10.5,columnspacing=2.8)
def finish(fig,name):
    legend(fig)
    for ext in ('png','pdf'):
        fig.savefig(IMAGES/(name+'.'+ext),dpi=300,facecolor='white')
    plt.close(fig)
def lines(ax,x,idx,z):
    ax.plot(x,z,marker=['o','s'][idx],color=COLORS[idx],ls=['-','--'][idx],lw=1.9,
            ms=4,mec='white',mew=.65,clip_on=False)
#endregion

#region 主分析，固定验证曲线使用等比例的更新步数横轴
def validation():
    rows=table('validation_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(8.6,5.7))
    fig.subplots_adjust(left=.079,right=.973,bottom=.157,top=.937,wspace=.25,hspace=.55)
    for i,key in enumerate(('6015','6026')):
        for j,(title,ids) in enumerate([(label('每类 5、10 个','5 or 10 per class'),[5,10]),(label('每类 100 至 1,000 个','100 to 1,000 per class'),[100,250,500,1000])]):
            ax=axes[i,j]
            style(ax,key+'   '+title,.27,1.018,label('验证细胞 AUC','Validation AUC') if j==0 else '',[.3,.5,.7,.9,1.])
            ax.set_xticks([0,16,32,48,64,80,96])
            ax.set_xlim(-1,97)
            if i==1:ax.set_xlabel(label('参数更新步数','Update steps'),color=SUB,labelpad=3)
            ax.axhline(.9,lw=1.1,ls=':',color='#7C93A2')
            for c,tag in enumerate(TAGS):
                seq=[]
                for step in STEPS:
                    point=[float(r['auc']) for r in rows if r['device']==key and int(r['b']) in ids
                           and r['arm']==tag and int(r['step'])==step]
                    assert len(point)==len(ids)*len(SEEDS)
                    seq.append(np.mean(point))
                lines(ax,STEPS,c,seq)
    finish(fig,'fig02_validation')
#endregion

#region 历史评价样本结果，各标注量等间距绘制
def endpoint():
    s=table('paired_auc.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.68))
    fig.subplots_adjust(left=.08,right=.975,bottom=.253,top=.88,wspace=.22)
    for i,key in enumerate(('6015','6026')):
        ax=axes[i]
        style(ax,key+'   '+[label('11 份历史样本','11 samples'),label('15 份历史样本','15 samples')][i],-.02,1.02,label('样本 AUC','Sample AUC') if i==0 else '',[0,.25,.5,.75,1.])
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        ax.axhline(.5,lw=1.1,ls=':',color='#788C99')
        ax.set_xticks(range(8),[str(b) for b in BUDGETS])
        ax.set_xlabel(label('每类拟合细胞数','Labeled cells per class'),color=SUB,labelpad=5)
        ax.set_xlim(-.15,7.25)
        for c,tag in enumerate(TAGS):
            q=[next(float(row[tag]) for row in s if row['device']==key and row['group']==str(b)
                    and row['method']=='fraction') for b in BUDGETS]
            lines(ax,np.arange(8),c,q)
    finish(fig,'fig03_samples')
#endregion

#region 补充的最高档延长训练结果，不跨种子混合不同观察期
def extended():
    rows=table('long_curves.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.5))
    fig.subplots_adjust(left=.079,right=.976,bottom=.27,top=.88,wspace=.22)
    for i,key in enumerate(('6015','6026')):
        ax=axes[i]
        style(ax,key+'   每类 1,000 个',.27,1.015,label('验证细胞 AUC','Validation AUC') if i==0 else '',[.3,.5,.7,.9,1.])
        ax.axhline(.9,lw=1.1,ls=':',color='#788C99')
        ax.axvline(96,lw=1,ls=':',color='#788C99')
        ax.text(102,.332,label('主分析终点','96 steps'),fontsize=9,color=SUB)
        ax.set_xticks([0,48,96,160,224,288,352,384])
        ax.set_xlabel(label('参数更新步数','Update steps'),color=SUB,labelpad=4)
        ax.set_xlim(-4,388)
        for c,tag in enumerate(TAGS):
            subset=[r for r in rows if r['device']==key and r['arm']==tag]
            steps=sorted(set(int(s['step']) for s in subset))
            assert len(steps)==21 and len(subset)==63
            seq=[np.mean([float(r['auc']) for r in subset if int(r['step'])==step]) for step in steps]
            lines(ax,steps,c,seq)
    finish(fig,'fig04_extended')
#endregion

if __name__=='__main__':
    validation()
    endpoint()
    extended()
