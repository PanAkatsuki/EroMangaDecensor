import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from PIL import Image
import repair
import test_texture as cases
from concurrent.futures import ProcessPoolExecutor
def one(i):
    ref,g,d,r,k=cases.pattern(i)
    im=Image.fromarray(g)
    rim=abs(d)<1.85
    inner=d>2.75
    arr=[]
    for mode in ('uniform','edge'):
        fx,info=repair.restore(im,[r],block_type=mode)
        q=np.abs(np.asarray(fx.convert('L'),dtype='f')-ref)
        arr.extend((float(q[rim].mean()),float(q[inner].mean())))
    return k,arr
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(one,range(20000,20300),chunksize=3))
    print('类别 / 样本数 / 5.5 边缘与内部、分区边缘与内部 / 分区边缘误差较低的样本数')
    labels=['细线','网点','排线','底色','加深内缘']
    for kind in range(5):
        x=np.array([v for k,v in rows if k==kind])
        print(labels[kind],len(x),x.mean(0),sum(x[:,2]<x[:,0]),flush=True)
