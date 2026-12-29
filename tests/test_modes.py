"""双模式离线回归。仅生成几何测试图，不读取本机漫画目录。"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys, tempfile, json, threading, subprocess
from pathlib import Path
from dataclasses import replace
import numpy as np
from PIL import Image
import clean_beta as api, clean_batch as cb, engine55, repair, polyshape, bookmode
from test_recovery import pattern

def verify(batch):
    for i,page in enumerate(batch.pages):
        assert page['status'] in cb.DONE,page
        paths=batch.paths(i)
        src,regs=batch.open_page(api,i)
        data=json.loads(paths['detections.json'].read_text('utf8'))
        assert (data['block_type'],data['scanner'])==(batch.block_type,batch.scanner)
        if batch.scanner=='modern':assert len(regs)>=3 and all(r.x<470 for r in regs)
        target=engine55.restore(src,regs) if batch.block_type=='uniform' else repair.restore(src,regs,block_type='edge')
        with Image.open(paths['clean.'+batch.fmt]) as actual:
            assert np.array_equal(target[0],actual)

def test(root,exe=None):
    os.environ['MANGADECENSOR_PREFS_DIR']=str(root/'prefs')
    source=root/'原图'
    source.mkdir()
    for n in (0,1,2):pattern(n%2).save(source/f'{n}.png')
    before={f:cb.digest(f) for f in source.iterdir()}
    im=pattern(1)
    regs=api.detect_page(im)[1]
    r=regs[0]
    poly=r.reshape([tuple(r.point(a,b)) for a,b in [(-1,-1),(1,-1),(1,1),(0,1),(0,-.1),(-1,0)]])
    clipped=replace(r,margin=0.)
    uniform=engine55.restore(im,regs)
    test55=repair.restore(im,regs,block_type='uniform',surface='auto')
    assert np.array_equal(uniform[0],test55[0]) and all(all(b[k]==v for k,v in a.items()) for a,b in zip(uniform[1],test55[1]))
    for mode in bookmode.TYPES:
        for shape in (poly,clipped):
            mask=np.array(polyshape.mask(im.size,[shape]))>0
            dst=np.asarray(repair.restore(im,[shape],block_type=mode)[0])
            assert not np.any(dst[~mask]!=np.array(im)[~mask])
            assert np.any(dst[mask]!=np.array(im)[mask])
        assert np.array_equal(im,repair.restore(im,[replace(r,override=0.)],block_type=mode)[0])
        dest=root/mode
        batch=cb.Batch.create(source,dest,fmt='webp',block_type=mode,auto_detect=True)
        stop=threading.Event()
        def notify(event,i,n,total):
            if event=='page':stop.set()
        batch.run(api,stop,notify,workers=1)
        assert [p['status']=='pending' for p in batch.pages]==[False,True,True]
        bookmode.remember(source,'edge' if mode=='uniform' else 'uniform')
        batch=cb.Batch.load(dest)
        assert batch.block_type==mode
        batch.run(api,workers=2)
        verify(batch)
        pic,regions=batch.open_page(api,0)
        batch.manual(api,0,pic,tuple(replace(b,override=.74) for b in regions))
        verify(cb.Batch.load(dest))
        print(mode,'polygon, clipped mask, serial, pause, parallel resume and manual edit OK',flush=True)
        if exe:
            cmd=[str(exe),'--export','--auto-detect','--block-type',mode,'--format','png','-j','2',str(source),'-o',str(root/(mode+'exe'))]
            subprocess.run(cmd,timeout=90,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
            frozen=cb.Batch.load(root/(mode+'exe'))
            assert frozen.block_type==mode
            verify(frozen)
            print(mode,'EXE parallel batch png OK',flush=True)
    job=cb.Batch.create(source,root/'legacy',fmt='png',block_type='uniform',scanner='legacy',auto_detect=True)
    assert job.scanner=='modern' and job.doc['scanner']=='modern'
    job.run(api,workers=2)
    verify(cb.Batch.load(job.root))
    assert bookmode.for_document({'version':'3.0 Beta 5.5'})==('uniform','modern')
    assert bookmode.for_document({'version':'Decensor175 1.3'})==('edge','modern')
    assert all(cb.digest(f)==checksum for f,checksum in before.items())
    assert set(source.iterdir())==set(before)
    print('older versions, input integrity OK',flush=True)

if __name__=='__main__':
    exe=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None
    with tempfile.TemporaryDirectory() as tmp:test(Path(tmp),exe)
