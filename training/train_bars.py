"""用人工审核候选的数值特征重建选框分类器。默认只验证，不覆盖权重。"""
from pathlib import Path
import numpy as np
import argparse


def train(xx,yy,nt=100):
    rng=np.random.default_rng(701)
    nodes=np.zeros((nt,1<<9,3),dtype='f')
    def build(idx,num,depth):
        lab=yy[idx]
        base=lab.mean()
        tree[num,2]=base
        if depth>=8 or len(lab)<8 or base in (0.,1.):return
        f=rng.choice(xx.shape[1],9,replace=False)
        X=xx[np.ix_(idx,f)]
        threshold=X[rng.integers(len(X),size=(5,len(f))),np.arange(len(f))]
        mask=(X[:,None,:]<threshold).reshape(len(lab),-1)
        nl=mask.sum(0)
        nr=len(lab)-nl
        y=mask.T@lab
        gain=(y-nl*base)**2/np.maximum(1,nl*nr)
        gain[(nl<3)|(nr<3)]=0.
        j=gain.argmax()
        if gain[j]<=0:return
        tree[num]=[f[j%len(f)],threshold.ravel()[j],-1.]
        build(idx[mask[:,j]],2*num,depth+1)
        build(idx[~mask[:,j]],2*num+1,depth+1)
    for tree in nodes:
        build(rng.integers(len(xx),size=len(xx)),1,0)
    return nodes

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--samples',type=Path,required=True,help='自己的特征文件，包含 N×57 的 features 和 N 个 labels')
    p.add_argument('--out',type=Path,help='指定全新 npz 文件，否则仅与当前模型核对')
    args=p.parse_args()
    folder=Path(__file__).resolve().parent
    with np.load(args.samples,allow_pickle=False) as sample:
        x,y=sample['features'],sample['labels']
        if x.ndim!=2 or x.shape[1]!=57 or y.shape!=(len(x),) or not len(x):
            p.error('需要 N×57 的 features 和等长的一维 labels，N 大于零。')
        if not np.isfinite(x).all() or not np.isin(y,(0,1)).all():
            p.error('特征必须是有限值，标签只能为 0 或 1。')
        model=train(x,y.astype(float))
    if args.out:
        with args.out.open('xb') as f:
            np.savez_compressed(f,forest=model)
    else:
        with np.load(folder.parent/'src'/'ranker.npz',allow_pickle=False) as check:
            np.testing.assert_array_equal(model,check['forest'])
        print("Rebuild matches ranker.npz")
