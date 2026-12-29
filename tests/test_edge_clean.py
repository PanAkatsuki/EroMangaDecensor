"""净化回归。直接运行测试 300 张几何样本，接受起始编号和张数。"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import numpy as np
from PIL import Image
import cv2
import repair, edge_clean, polyshape
from test_texture import pattern
cv2.setNumThreads(1)

def measure(i):
    ref,raw,d,r,k=pattern(i)
    im=Image.fromarray(raw)
    def fx(v):
        return np.asarray(repair.restore(im,[r],clean_strength=v)[0].convert('L'),dtype='f')
    old,new=fx(0),fx(edge_clean.DEFAULT)
    err,changed=abs(old-ref),new!=old
    err1=abs(new-ref)
    edge=abs(d)<2.5
    assert np.all((new>=old)&((old>=165)|~changed))
    assert not np.any(changed & (np.asarray(polyshape.mask(im.size,[r]))==0))
    return k,np.array([1,edge.sum(),err[edge].sum(),err1[edge].sum(),changed.sum(),
                       (changed&(ref<150)).sum(),(err1<err).sum(),(err1>err).sum(),(err1>err+12).sum()])

def checks():
    n=83
    y,x=np.mgrid[0:n,0:n]
    d=(x-39).astype('f')
    m=(d>=0).astype('f')
    tr=.42
    profile=(tr,m,d,30,.81,None)
    sides=[d,*[np.full_like(d,100) for _ in range(3)]]
    normals=[(1,0),(-1,0),(0,-1),(0,1)]
    g=np.full_like(d,240.)
    g[22,40]=205
    g[27:30,40]=219
    g[38,:]=55
    g[38,40]=189
    g[47,41]=208
    g[50,42]=208
    g[60:,3::3]=100
    g[66,40]=210
    g[9,40]=205
    mask=np.ones_like(g,bool)
    mask[9,40]=False
    raw=g*(1-(1-tr)*m)
    raw[47,41]=g[47,41]
    a,b,c=[edge_clean.clean(g,raw,profile,sides,normals,mask,v) for v in (0,50,100)]
    assert np.array_equal(g,a)
    assert g[22,40]<b[22,40]<c[22,40]<240 and 230<c[28,40]<240
    assert np.array_equal(c[38,:],g[38,:]) and c[47,41]==208 and c[50,42]==208
    assert c[9,40]==205 and c[66,40]==210
    for num in (3051,3067,3097):
        ref,raw,d,r,k=pattern(num)
        im=Image.fromarray(raw)
        for mode,method in [('uniform','local'),('edge','classic'),('edge','v13')]:
            first,second=[repair.restore(im,[replace(r,method=method)],block_type=mode,clean_strength=v) for v in (0,100)]
            assert np.array_equal(first[0],second[0]) and first[1]==second[1]
    print('off, strength, foreground, stroke, mask and legacy routes OK',flush=True)

if __name__=='__main__':
    checks()
    start=int(sys.argv[1]) if len(sys.argv)>1 else 4000
    n=int(sys.argv[2]) if len(sys.argv)>2 else 300
    sums=np.zeros((5,9))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k,z in pool.map(measure,range(start,start+n),chunksize=4):sums[k]+=z
    print('type / samples / edge pixels / absolute error before and after / changed / dark reference / improved / worse / worse by >12 / edge MAE')
    for name,z in zip(('lines','dots','hatch','flat','rim'),sums):
        if z[1]:print(name,z.astype(int),np.round(z[2:4]/z[1],4))

