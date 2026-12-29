"""网点优选测试。只用已知灰度的合成波形和几何图，所有导出均在临时目录。"""
import sys, os, tempfile, json, subprocess, threading
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import cv2
from PIL import Image
from test_adaptive_screen import wave, fixture, solve
from test_texture import pattern
from test_surface import bend
import clean_beta as api, clean_batch as cb, annotations, repair
import adaptive_screen as grid, screen_balance as sb, surfaces, polyshape
cv2.setNumThreads(1)


def metrics(data, truth, dist):
    e = abs(data-truth.astype(float))
    return [e[dist>3].mean(), e[abs(dist)<2].mean()]


def workload(index):
    # 使用几种常见周期、纸色、网点对比度和压缩参数，不固定某一张图的相位。
    pitch, i = index
    rng = np.random.default_rng(i+8302)
    alpha = rng.uniform(.37,.76)
    y,x = np.mgrid[:180,:220]
    theta = rng.uniform(-55,55)
    width = rng.uniform(17,44)
    height = rng.uniform(78,151)
    u = x/pitch+rng.random()
    v = y/pitch+rng.random()
    a,b = np.cos(2*np.pi*u),np.cos(2*np.pi*v)
    m = rng.uniform(135,189)
    amp = rng.uniform(40,88)
    carrier = a*b
    if i%3==1:
        carrier = np.tanh(2.3*carrier)
    if i%3==2:
        carrier = .23-.98/(1+np.exp(-11*(carrier-.3)))
    base = m+rng.uniform(-.13,.13)*(x-110)+rng.uniform(-.08,.08)*(y-90)
    stroke = abs(y-(.19*x+68+.0009*(x-110)**2))<1.35
    ref = np.clip(np.rint(base + amp*carrier),0,255)
    if i%2:
        ref[stroke] = 16
    r = api.Region(110,90,height,width,theta)
    sides,_,_ = repair.geometry(ref.shape,r.rect())
    d = np.minimum.reduce(sides)
    blur = rng.uniform(.36,.81)
    mask = repair.cdf(np.clip(d/blur,-6,6))
    raw = np.clip(np.rint(ref*(1-alpha*mask)),0,255).astype('uint8')
    if i%4!=0:
        buf = cv2.imencode('.webp',raw,[cv2.IMWRITE_WEBP_QUALITY,int(rng.integers(69,95))])[1]
        raw = cv2.imdecode(buf,cv2.IMREAD_GRAYSCALE)
    im = Image.fromarray(raw)
    if i%5:
        r = replace(r,x=r.x+rng.normal(0,.31), y=r.y+rng.normal(0,.31),
                    w=r.w+rng.uniform(-.65,.65),h=r.h+rng.uniform(-.65,.65),
                    angle=r.angle+rng.uniform(-.16,.16))
    return ref,im,d,r


def compare(index):
    if type(index)==int:
        ref,raw,d,r,kind=pattern(index)
        im=Image.fromarray(raw)
    else:
        ref,im,d,r=workload(index)
    old,o = solve(im,r,'screen')
    prev,p = solve(im,r,'adaptive')
    new,n = solve(im,r,'smart')
    if n['surface_used']=='screen':
        assert np.array_equal(new,old)
    support = np.asarray(polyshape.mask(im.size,[r]))>0
    assert np.array_equal(new[~support], np.asarray(im)[~support])
    return np.array([*metrics(old,ref,d), *metrics(prev,ref,d), *metrics(new,ref,d),
                     n['surface_used']=='screen',n['surface_used']=='smart',
                     n.get('screen_gain_pixels',0)>0,np.array_equal(new,old),
                     n.get('period_fallback', False)])


def summarize(name, rows):
    a=np.array(rows)
    print(name, len(a),'MAE 5.5 / 2.1 / 2.2 (core,rim)', a[:,:6].mean(0).round(4).tolist(),
          'legacy route, new route, enhanced, identical to 5.5, fallback',a[:,6:].sum(0).astype(int).tolist(),
          'wins vs 5.5', (a[:,4:6]<a[:,0:2]).sum(0).tolist(), 'wins vs 2.1',(a[:,4:6]<a[:,2:4]).sum(0).tolist(),flush=True)


def bench(start=0, count=48, hold=30600):
    with ProcessPoolExecutor(max_workers=3) as pool:
        for pitch in (2.976,3.443,3.472):
            summarize(pitch,list(pool.map(compare,[(pitch,i) for i in range(start,start+count)],chunksize=3)))
        indices=[i for i in range(hold,hold+300) if (i//3)%5==1]
        summarize('round dots '+str(hold),list(pool.map(compare,indices,chunksize=3)))


def check():
    assert surfaces.DEFAULT=='flat'
    for p in [2.976,3.0,3.443,3.472,4.,5.35]:
        im,r,ref,dist,_=fixture(period=p,phase=1,angle=17,webp=80,stroke=True)
        for kind in ('uniform','edge'):
            for shape in (r,bend(r,2)):
                new,info=solve(im,shape,'smart',kind)
                old,_=solve(im,shape,'screen',kind)
                assert info['opacity_used']==r.override
                if abs(p-round(p))<.05:
                    assert info['screen_route']=='5.5' and np.array_equal(new,old), info
                else:
                    assert info['screen_route']=='2.2' and abs(info['period_px']-p)<.01,info
                assert np.array_equal(solve(im,replace(shape,override=0),'smart',kind)[0],im.convert('L'))
                assert np.array_equal(solve(im,replace(shape,surface_override='smart'),'screen',kind)[0],new)
                assert np.array_equal(solve(im,replace(shape,surface_override='screen'),'smart',kind)[0],old)
                assert np.array_equal(new[dist < -7],np.asarray(im.convert('L'))[dist < -7])
    plain = Image.fromarray(np.where(dist>0,95,210).astype('uint8'))
    for kind in ('uniform','edge'):
        out,info = solve(plain,r,'smart',kind)
        assert info['period_fallback'] and info['surface_used']=='flat'
        assert np.array_equal(out,solve(plain,r,'flat',kind)[0])
    big=api.Region(600,600,1090,1090,override=.49)
    assert solve(Image.new('L',(1200,1200),100),big,'smart')[1]['screen_route']=='simple'
    print('manual, zero, automatic routing, override, flat fallback, oversized, polygons and outside pixels OK',flush=True)
    mask = np.zeros((144,192))
    mask[30:120,30:160]=1.
    core=np.s_[50:100,60:120]
    scores=[]
    for k in range(8):
        ref=wave(3.443,k)
        fit=grid.detect(ref)
        hf=ref-160.
        src=160+hf*(1-mask*.25)
        clean=sb.filter_tone(src,mask,fit)
        assert np.array_equal(src[mask==0],clean[mask==0])
        assert np.array_equal(ref,sb.filter_tone(ref,mask,fit))
        def ratio(data):
            return np.mean((data[core]-160.)*hf[core])/np.mean(hf[core]**2)
        scores.append([ratio(grid.filter_tone(src,mask,fit)),ratio(clean)])
    print('75% input amplitude, 2.1 / 2.2',np.mean(scores,axis=0).round(5),flush=True)
    assert np.mean(scores,axis=0)[1]>.94


def batches(base, exe=None):
    folder=base/'inputs'
    folder.mkdir()
    entries={}
    options=(None,'adaptive25','smart','screen','adaptive','flat','auto','adaptive22','adaptive24','adaptive_phase','adaptive_continuous','adaptive_lite','adaptive_rim','adaptive_phase_rim')
    for n,choice in enumerate(options):
        pitch=2.976 if n==0 else 3.443
        im,r,*_=fixture(period=pitch,phase=n,noise=3.,angle=17,stroke=True)
        if choice=='adaptive_lite':
            from test_white import make
            im,r,*_=make(p=3.443)
            im=im.convert('RGB')
        if choice=='adaptive_phase_rim':
            from test_white import make
            im,r,*_=make(noise=9.,drop=18.)
            im=im.convert('RGB')
        if choice=='adaptive_rim':
            from test_phase_rim import fixture as edge_fixture
            im,r,*_=edge_fixture(3.23,-26.)
            im=im.convert('RGB')
        if choice=='adaptive24':
            from test_screen_tone import signal
            im,r,*_=signal('narrow',81100)
            im=im.convert('RGB')
        path=folder/f'{n}.png'
        im.save(path)
        item=replace(bend(r,2.) if n==2 else r,surface_override=choice,override=r.override if choice in ('adaptive_lite','adaptive_rim','adaptive_phase_rim') else None)
        entries[path.name]=annotations.snapshot(api,im,(item,),(),cb.digest(path))
    def verify(job):
        assert job.surface=='adaptive_paper'
        for n,row in enumerate(job.pages):
            assert row['status'] in cb.DONE,row
            page,rs=job.open_page(api,n)
            choice=options[n] if options[n] in (None,'flat') else 'adaptive_paper'
            assert len(rs)==1 and rs[0].surface_override==choice
            expected,info=repair.restore(page,rs,block_type=job.block_type,surface='adaptive_paper')
            paths=job.paths(n)
            meta=json.loads(paths['detections.json'].read_text(encoding='utf8'))['detections'][0]
            assert meta['surface_requested']==(choice or 'adaptive_paper')
            assert meta['surface_used']==info[0]['surface_used']
            if options[n]=='adaptive24' and job.block_type=='uniform':
                assert meta['tone_clip_pixels']>0 and meta['tone_rim_pixels']>=0
                assert meta['tone_clip_pixels']==info[0]['tone_clip_pixels']
                assert meta['tone_rim_pixels']==info[0]['tone_rim_pixels']
                assert meta['inverse_pixels']==info[0]['inverse_pixels']>0
                assert meta['inverse_sides']==len(meta['inverse_profiles'])>0
            if options[n]=='adaptive_rim' and job.block_type=='uniform':
                assert meta['phase_edge_pixels']==info[0]['phase_edge_pixels']>0
                assert meta['phase_edge_windows']==info[0]['phase_edge_windows']>0
            if options[n]=='adaptive_phase_rim' and job.block_type=='uniform':
                assert meta['noisy_white_pixels']==info[0]['noisy_white_pixels']>0
            if options[n]=='adaptive_lite':
                assert meta['white_pixels']==info[0]['white_pixels']>0
                assert meta.get('segment_pixels')==info[0].get('segment_pixels')
            if n<=2:
                assert meta['screen_route']=='paper'
                assert meta.get('phase_grids')==info[0].get('phase_grids')
                assert meta.get('phase_paper_pixels')==info[0].get('phase_paper_pixels')
                assert meta.get('phase_rim_pixels')==info[0].get('phase_rim_pixels')
                assert abs(meta['period_detected_px']-(2.976 if n==0 else 3.443))<.02
            with Image.open(paths['clean.'+job.fmt]) as restored:
                assert np.array_equal(restored,expected)
    job=cb.Batch.create(folder,base/'initial',marks=entries,block_type='uniform',surface='smart')
    stop=threading.Event()
    def pause(event,*args):
        if event=='page':stop.set()
    job.run(api,stop,pause,workers=1)
    assert job.pages[1]['status']=='pending'
    job=cb.Batch.load(job.root)
    job.run(api,workers=2)
    verify(job)
    print('migrated grid overrides, serial and parallel resume OK',flush=True)
    if exe:
        for kind,fmt in (('uniform','png'),('edge','png'),('uniform','webp'),('edge','webp')):
            dest=base/(kind+'-'+fmt)
            subprocess.run([exe,'--export',folder,'--marks',job.root/'batch.json','--surface','adaptive_paper',
                            '--block-type',kind,'--format',fmt,'-j','2','-o',dest],check=True,timeout=110,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            exported=cb.Batch.load(dest)
            assert exported.fmt==fmt
            verify(exported)
            print('EXE',kind,fmt,'adaptive_paper, overrides and pixels OK',flush=True)
    assert all(cb.digest(p)==entries[p.name]['source_sha256'] for p in folder.iterdir())


if __name__=='__main__':
    check()
    if len(sys.argv)==1:
        bench()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['MANGADECENSOR_PREFS_DIR']=str(Path(tmp)/'prefs')
        batches(Path(tmp), Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)
