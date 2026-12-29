import numpy as np
from pathlib import Path
import time,sys,math
root=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
dest.mkdir(parents=True,exist_ok=True)
if (dest/'strokes.npz').exists():raise FileExistsError('请传入一个不含权重文件的新目录，避免覆盖已有模型。')
rng=np.random.default_rng(11207)
fs=sorted((root/'dataset').glob('*.npz'))
def read(fs):
    x=np.empty((len(fs)*8640,151),dtype='f')
    y=np.empty((len(x),1),dtype='f')
    for i,f in enumerate(fs):
        with np.load(f) as p:
            x[8640*i:8640*(i+1)]=p['x']
            y[8640*i:8640*(i+1),0]=p['y']
    return x,y
x,y=read(fs[:-4]);vx,vy=read(fs[-4:])
print('train/valid',len(y),len(vy),'original mae',abs(vy).mean()*32,flush=True)
dims=[151,112,72,48,1]
params={}
for i,(a,b) in enumerate(zip(dims,dims[1:])):
    params['w%d'%i]=(rng.standard_normal((a,b))*math.sqrt((1.6 if b>1 else .02)/a)).astype('f')
    params['b%d'%i]=np.zeros(b,dtype='f')
m={k:np.zeros_like(v) for k,v in params.items()}
v={k:np.zeros_like(v) for k,v in params.items()}
def forward(inp):
    z=[inp]
    for i in range(4):
        o=z[-1]@params['w%d'%i]+params['b%d'%i]
        z.append(np.maximum(o,o*.08) if i<3 else o)
    return z
t=0
def train(inp,target,lr):
    global t
    t+=1
    z=forward(inp)
    delta=z[-1]-target
    up=(delta/np.sqrt(.037+delta*delta)+.12*delta)/len(inp)
    for i in range(3,-1,-1):
        kw,kb='w%d'%i,'b%d'%i
        if i<3:up*=.08+.92*(z[i+1]>0.)
        dw=z[i].T@up
        db=up.sum(0)
        if i:up=up@params[kw].T
        for key,gradient in ((kw,dw),(kb,db)):
            m[key]*=.9
            m[key]+=.1*gradient
            v[key]*=.997
            v[key]+=.003*gradient*gradient
            params[key]-=lr*((math.sqrt(1.-.997**t)/(1.-.9**t))*m[key]/(np.sqrt(v[key])+1.e-7)+.003*params[key])
def indices():
    a=np.arange(147).reshape(3,7,7)
    return [np.r_[np.rot90(a[:,:,::flip],rot,(1,2)).ravel(),147:151] for flip in (1,-1) for rot in range(4)]
syms=indices()
start=time.perf_counter()
epochs=int(sys.argv[2])
best=100.
for e in range(epochs):
    groups=rng.permutation(len(x)).reshape(-1,960)
    for k,idx in enumerate(groups):
        g=(e+k/len(groups))/epochs
        rate=.000105+.00195*min(1.,.04+t/310)*(.5+.5*np.cos(np.pi*g))
        inp=x[idx]
        if k%5:inp=inp[:,syms[int(rng.integers(8))]].copy(order='C')
        train(inp,y[idx],rate)
    yhat=forward(vx)[-1]
    score=abs(yhat-vy).mean()*32
    if score<best:
        best=score
        np.savez(dest/'strokes.npz',**params)
    if e%3==0 or e==epochs-1:
        print('epoch',e+1,'mae',round(float(score),4),'seconds',round(time.perf_counter()-start,2),flush=True)

