from ui_locale import tr
"""合成网纹、线条和低饱和度纸色。验证四种组合与原有的灰度合成完全一致。"""
from dataclasses import replace
from pathlib import Path
import os, tempfile, sys, subprocess, time, json
import tkinter as tk
import app_info, clean_batch as cb
from unittest.mock import patch

import numpy as np
from PIL import Image

import chroma
import clean_beta as api
import polyshape
import repair
import surfaces


def fixture(tint=(3,-2), cast=(4,-3), angle=17., paper=False):
    r = api.Region(111.,93.,146.,42.,angle,override=.46)
    y,x = np.mgrid[:186,:222]
    u,v = r.axes()
    dx,dy = x+.5-r.x,y+.5-r.y
    a,b = (dx*u[0]+dy*u[1], dx*v[0]+dy*v[1])
    d = np.minimum(.5*r.w-np.abs(a), .5*r.h-np.abs(b))
    # 添加斜贯选区的实线以及大面积同调子的网纹。
    tone = np.full(a.shape,192.) if paper else 172.+57.*np.cos(2*np.pi*x/3.44)*np.cos(2*np.pi*y/3.44)
    tone[abs(x+.23*y-104)<1.75]=22.
    mask = repair.cdf(np.clip(d/.535,-5.,5.))
    luma = np.rint(tone*(1.-r.override*mask)).astype('int32')
    shifts = np.rint(np.array(tint) + mask[...,None]*np.array(cast)).astype('int32')
    red,blue=shifts[...,0],shifts[...,1]
    green = luma-((19595*red+7471*blue+32768)>>16)
    data = np.stack((green+red,green,green+blue),axis=-1)
    return Image.fromarray(np.clip(data,0,255).astype('uint8')),r,d,b


def compare(pic,regions,kind='uniform',surface='flat'):
    with patch.object(chroma,'snapshot',return_value=None):
        baseline,_=repair.restore(pic,regions,block_type=kind,surface=surface)
    output,reports=repair.restore(pic,regions,block_type=kind,surface=surface)
    old,new=np.asarray(baseline),np.asarray(output)
    changed=np.any(old!=new,axis=-1)
    assert np.array_equal(output.convert('L'),baseline.convert('L'))
    assert not np.any(changed & np.all(old==np.asarray(pic.convert('RGB')),axis=-1))
    assert not np.any(changed & (np.asarray(polyshape.mask(pic.size,regions))==0))
    return old,new,changed,reports


def cases():
    for kind in ('uniform','edge'):
        for mode in ('flat',surfaces.GRID):
            pic,r,d,_=fixture()
            old,new,changed,info=compare(pic,[r],kind,mode)
            assert info[0]['chroma_pixels']==changed.sum()
            interior=(d>4)&(np.asarray(pic.convert('L'))>35)
            def distance(p):
                return np.abs(p[interior,0].astype(float)-p[interior,2]-5).mean()
            assert distance(new) < distance(old)*.20, (kind,mode,distance(old),distance(new))
            assert not np.any(changed & (np.asarray(pic.convert('L'))<16))
            print('Chroma',kind,mode,round(distance(old),3),round(distance(new),3),flush=True)

    for tint,cast in (((-2,3),(-4,3)),((2,4),(2,5)),((0,0),(4,-4)),((4,-2),(-3,1))):
        pic,r,d,_=fixture(tint,cast,angle=-38.,paper=True)
        old,new,changed,info=compare(pic,[r])
        assert changed.sum()>2000, (tint,cast,info)
        sel=(d>5)&(np.asarray(pic.convert('L'))>35)
        assert np.max(np.abs(chroma._diff(new[sel]).mean(axis=0)-tint))<.65
    for tint,cast in (((0,0),(0,0)),((3,-2),(0,0)),((-4,1),(0,0)),((2,-1),(1,0)),((47,-36),(5,-2))):
        pic,r,_,_=fixture(tint,cast)
        assert not compare(pic,[r])[2].any(), (tint,cast)
    pic,r,d,b=fixture()
    assert not compare(pic,[replace(r,override=0.)])[2].any()
    assert not compare(pic.convert('L'),[r])[2].any()
    # 可靠的框外样本不足，或者不同侧纸色互相矛盾。
    far=replace(r,w=420,h=360)
    assert not compare(pic,[far])[2].any()
    split=np.asarray(pic).copy()
    alt=np.asarray(fixture((-6,5))[0])
    mask=(b>0)&(d<-2)
    split[mask]=alt[mask]
    assert not compare(Image.fromarray(split),[r])[2].any()
    # 选框交叠、非矩形轮廓、外框裁剪与局部彩色笔触。
    poly=replace(r,inner_vertices=tuple(tuple(r.point(a,b)) for a,b in
                    ((-1,-1),(1,-1),(1,1),(.6,.85),(.35,1),(-1,1))),
                 independent=True, vertices=((14.,9.),(145.,9.),(145.,175.),(14.,175.)))
    rgb=np.asarray(pic).copy()
    rgb[91:96,106:115]=(112,44,64)
    pic=Image.fromarray(rgb)
    old,new,changed,info=compare(pic,[poly])
    assert changed.sum()>1000 and not changed[:,145:].any() and not changed[91:96,106:115].any()
    once=compare(pic,[r])[1]
    _,twice,_,info=compare(pic,[r,r])
    assert np.array_equal(once,twice) and 'chroma_pixels' not in info[-1]
    rng=np.random.default_rng(482)
    rgb=rng.integers(0,256,(512,512,3),dtype='uint8')
    flat=rgb.reshape(-1,3)
    lum=chroma._luma(flat)
    assert np.array_equal(lum,np.asarray(Image.fromarray(rgb).convert('L')).ravel())
    test=chroma._encode(lum,rng.uniform(-28,28,(len(lum),2)),flat)
    assert np.array_equal(lum,chroma._luma(test))
    print('Chroma controls, exact luma, all four combinations OK',flush=True)


def exported(exe):
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        os.environ['MANGADECENSOR_PREFS_DIR']=str(base/'prefs')
        os.environ['LOCALAPPDATA']=tmp
        pic,r,*_=fixture()
        src=base/'source.png'
        pic.save(src)
        sample=base/'input'
        api.save(src,pic,[r],sample,fmt='png',block_type='uniform',surface=surfaces.GRID,source_hash=cb.digest(src))
        expected,records=repair.restore(pic,[r],block_type='uniform',surface=surfaces.GRID)
        assert records[0]['chroma_pixels']>800
        for fmt in ('png','webp'):
            target=base/fmt
            subprocess.run([str(exe),'--export',str(src),'--marks',str(sample/'detections.json'),'--block-type','uniform','--surface',surfaces.GRID,'--format',fmt,'-o',str(target)],check=True,timeout=90,creationflags=subprocess.CREATE_NO_WINDOW)
            with Image.open(target/('clean.'+fmt)) as result:
                assert np.array_equal(np.asarray(result.convert('RGB')),np.asarray(expected))
            doc=json.loads((target/'detections.json').read_text('utf8'))
            assert doc['pipeline']==surfaces.CURRENT_FLOW and doc['version']==app_info.TITLE
            assert doc['detections'][0]['chroma_pixels']==records[0]['chroma_pixels']
            print(fmt,'frozen pixels equal',records[0]['chroma_pixels'],flush=True)
        root=tk.Tk()
        root.attributes('-alpha',0.)
        ed=api.Editor(root,block_type='uniform',surface=surfaces.GRID)
        failures=[]
        root.report_callback_exception=lambda *args:failures.append(args)
        def wait():
            start=time.monotonic()
            while True:
                root.update()
                if failures:raise AssertionError(failures)
                if time.monotonic()-start>30:raise TimeoutError
                if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer):return
                time.sleep(.015)
        try:
            wait()
            ed.load(src)
            wait()
            ed.commit((r,),0)
            wait()
            for size in ('880x580','1600x950'):
                root.geometry(size)
                wait()
                ed.draw_right()
                wait()
                label=ed.notes[1]
                print(size,label['text'],label.winfo_width(),label.winfo_reqwidth(),flush=True)
                assert label.winfo_width()>=label.winfo_reqwidth()
                assert tr('色度校准 {0} 框',1) in label['text'] if size=='1600x950' else label['text']==tr('校色 {0}',1)
                assert np.array_equal(ed.results[ed.regions][0],expected)
        finally:ed.close()
    print('Frozen export chroma OK',flush=True)


if __name__=='__main__':
    cases()
    if len(sys.argv)==2 and sys.argv[1].lower().endswith('.exe'):
        exported(Path(sys.argv[1]).resolve())
