"""2.0 恢复选项、局部变形和并行输出回归。只用临时生成的几何样本。"""
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import os,sys,json,tempfile,subprocess,threading
import numpy as np
from PIL import Image
import clean_beta as api, clean_batch as cb, repair, frame_edit as fr, annotations, engine55
import texture

def example(hatch=True):
    y,x=np.mgrid[:240,:240]
    a=np.full(x.shape,236,dtype='uint8')
    a[(abs(x+.5-120)<=15)&(abs(y+.5-120)<=60)]=102
    if hatch:a[(x<101)&((x+y)%4==0)]=85
    return Image.fromarray(a).convert('RGB'),api.Region(120,120,30,120,0)

def bend(r,delta):
    q=list(fr.inner(r))
    q.insert(1,tuple(r.point(0,-1)+r.axes()[1]*delta))
    return fr.inner_shape(r,q)

def checks():
    im,r=example()
    plain=example(False)[0]
    for kind in ('edge','uniform'):
        def run(im,r,**kw):
            img,info=repair.restore(im,[r],block_type=kind,**kw)
            return np.asarray(img.convert('L'),dtype=int),info[0]
        with patch('restoration.sampling.screen_period',side_effect=AssertionError('unexpected scan')),patch.object(texture,'phase',side_effect=AssertionError('screen processing')):
            for shape in (r,bend(r,3)):
                a,i=run(im,shape)
                b,u=run(im,replace(shape,surface_override='flat'),surface='screen')
                assert i['period_px']==0 and i['surface_used']=='flat' and np.array_equal(a,b)
        for shape in (r,bend(r,3)):
            _,auto=run(im,shape,surface='auto')
            _,manual=run(plain,shape,surface='screen')
            _,flat=run(plain,shape,surface='auto')
            assert auto['period_px']==4 and not auto['period_fallback'],auto
            assert manual['period_px']==4 and manual['period_fallback']
            assert flat['period_px']==0
        if kind=='uniform':
            assert np.array_equal(engine55.restore(im,[r])[0],repair.restore(im,[r],block_type=kind,surface='auto')[0])
        for surface in ('flat','auto','screen'):
            base,ref=run(im,r,surface=surface)
            for delta in [0,.0001,.1,3.]:
                a,i=run(im,bend(r,delta),surface=surface)
                assert i['period_px']==ref['period_px'] and i['opacity_used']==ref['opacity_used']
                assert np.array_equal(base[120:],a[120:])
                if delta<=.0001:assert np.array_equal(base,a)
                if delta==.1:assert abs(base-a).max()<8
                if delta==3:assert np.any(base!=a)
        print(kind,'flat bypass, auto 4 px, manual fallback, stable polygon and opposite side OK',flush=True)
    r2=api.Region(195,120,18,72,override=.4)
    a,u=repair.restore(im,[r,r2])
    b,v=repair.restore(im,[bend(r,4),r2])
    assert u[1]==v[1] and np.array_equal(np.array(a)[:,160:],np.array(b)[:,160:])
    big=api.Region(600,600,1090,1090,override=.49)
    page=Image.new('L',(1200,1200),100)
    a,u=repair.restore(page,[big])
    b,v=repair.restore(page,[bend(big,.0001)])
    assert u[0]['algorithm']==v[0]['algorithm']=='simple' and np.array_equal(a,b)
    ext=api.Region(90,100,30,94,override=.52)
    q=[(75,53),(165,53),(165,147),(75,147)]
    ext=fr.inner_shape(ext,q).reshape(q)
    assert np.array(repair.restore(Image.new('L',(240,240),100),[ext])[0])[100,155,0]>180
    print('same page isolation, oversized selection, extension beyond 32 px OK',flush=True)
    for invalid in ('bad',1,[],False):
        try:api.decode_marks({'image_size_wh':im.size,'detections':[dict(r.json(1,{}),surface_override=invalid)]},im.size)
        except ValueError:continue
        raise AssertionError(invalid)

def batch(base,exe):
    im,r=example()
    folder=base/'input'
    folder.mkdir()
    entries={}
    for n,choice in enumerate((None,'flat','screen','auto')):
        path=folder/f'{n}.png'
        im.save(path)
        regs=(replace(bend(r,2.),surface_override=choice),)
        entries[path.name]=annotations.snapshot(api,im,regs,(),cb.digest(path))
    def verify(job,surface):
        surface='flat' if surface=='flat' else 'adaptive_paper'
        assert job.surface==surface
        for j,row in enumerate(job.pages):
            assert row['status'] in cb.DONE,row
            im,regs=job.open_page(api,j)
            assert regs[0].surface_override==(None,'flat','adaptive_paper','adaptive_paper')[j]
            dest=job.paths(j)
            document=json.loads(dest['detections.json'].read_text('utf8'))
            ref,info=repair.restore(im,regs,block_type=job.block_type,surface=surface,algorithm=surface)
            assert document['surface']==surface and document['detections'][0]['surface_used']==info[0]['surface_used']
            with Image.open(dest['clean.'+job.fmt]) as img:assert np.array_equal(img,ref)
    job=cb.Batch.create(folder,base/'seed',block_type='edge',marks=entries,surface='screen')
    stop=threading.Event()
    def notify(event,*_):
        if event=='page':stop.set()
    job.run(api,stop,notify,workers=1)
    assert job.pages[1]['status']=='pending'
    job=cb.Batch.load(job.root)
    job.run(api,workers=2)
    verify(job,'screen')
    old=dict(job.doc)
    old.pop('surface')
    assert cb.Batch(job.root,old).surface=='auto'
    print('serial and parallel resume, overrides, metadata, legacy batch OK',flush=True)
    if exe:
        for mode in ('flat','auto','screen'):
            dest=base/mode
            subprocess.run([exe,'--export',folder,'--marks',job.root/'batch.json','--surface',mode,
                            '--block-type','edge','-j','2','-o',dest],check=True,timeout=70,creationflags=subprocess.CREATE_NO_WINDOW)
            verify(cb.Batch.load(dest),mode)
            print('EXE',mode,'parallel overrides and pixel equality OK',flush=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['MANGADECENSOR_PREFS_DIR']=str(Path(tmp)/'prefs')
        checks()
        batch(Path(tmp),Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)
