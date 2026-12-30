"""双框编辑与保存回归。在隔离的临时目录测试，不读已有用户标注。"""
import os, sys, tempfile, json, traceback, time, subprocess
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import tkinter as tk
import numpy as np
from PIL import Image
import clean_beta as api, clean_batch as cb, frame_edit as frames, annotations
import repair, classic55, poly_tone, polyshape as poly, algorithms
from test_recovery import pattern
from refit import allow_rim

def test_geometry(r,pic):
    size=pic.size
    outer=r.outline()
    for a in (-179.,-90.,-31.5,0.,23.,90.,179.9):
        original=replace(r,angle=a)
        both=frames.turn(original,12,'both')
        assert not both.vertices
        for n,corner in enumerate(frames.CORNERS):
            adjusted=frames.resize(original,'vertex',n,np.array([2.,-1.]),size,'inner')
            assert np.allclose(adjusted.point(*(-np.array(corner))),original.point(*(-np.array(corner))))
            assert adjusted.outline()==original.outline()
            assert adjusted.independent and frames.usable(adjusted,size)
            fixed=frames.resize(adjusted,'edge',n,np.array([-2.5,1.]),size,'outer')
            assert fixed.rect()==adjusted.rect() and fixed.outline()!=adjusted.outline()
            assert api.decode_marks({'image_size_wh':size,'detections':[fixed.json(1,{})]},size)==(fixed,)
        q=frames.move(original,np.array([2.,-3.]),size,'outer')
        assert q.rect()==original.rect() and np.allclose(np.asarray(q.outline())-original.outline(),[2.,-3.])
        s=frames.turn(q,29.35,'inner')
        assert s.outline()==q.outline() and s.rect()!=q.rect()
        t=frames.turn(s,14.,'outer')
        assert t.rect()==s.rect() and np.allclose(frames.pivot(s,'outer'),frames.pivot(t,'outer'))
        b=frames.move(t,np.array([-2.,3.]),size,'both')
        assert np.allclose(np.asarray(b.outline())-t.outline(),[-2.,3.])
        assert np.allclose(b.center()-t.center(),[-2.,3.])
    legacy=r.reshape(outer)
    old=legacy.json(1,{})
    old.pop('independent_frames')
    assert api.decode_marks({'image_size_wh':size,'detections':[old]},size)==(legacy,)
    print('corner anchors at 7 angles, inner/outer/group transforms, old JSON OK',flush=True)

def pixels(pic,r):
    ext=r.reshape([tuple(r.point(a,b)) for a,b in [(-1.55,-1.65),(1.55,-1.65),(1.55,1.65),(-1.55,1.65)]])
    cut=frames.contour(r,[tuple(r.point(a,b)) for a,b in [(-1.55,-1.65),(1.55,-1.65),(1.55,1.65),(0,1.65),(-.1,-.4),(-1.55,1.65)]],'outer')
    wide=replace(ext,independent=True)
    assert poly_tone.extended(ext) and not poly_tone.extended(wide)
    assert classic55.bounds_for_solver(wide).rect()==r.rect()
    mask=np.asarray(poly.mask(pic.size,[cut]))>0
    protected=np.asarray(poly.mask(pic.size,[r]))>0
    for mode in ('edge','uniform'):
        prior=repair.restore(pic,[r],block_type=mode)[0]
        full=repair.restore(pic,[wide],block_type=mode)[0]
        narrowed=repair.restore(pic,[cut],block_type=mode)[0]
        assert np.array_equal(np.asarray(prior)[protected],np.asarray(full)[protected])
        assert np.array_equal(np.asarray(narrowed)[mask],np.asarray(full)[mask])
        assert np.array_equal(np.asarray(narrowed)[~mask],np.asarray(pic)[~mask])
        assert not np.array_equal(narrowed,full)
        moved=frames.move(cut,np.array([2.,-2.]),pic.size,'inner')
        change=repair.restore(pic,[moved],block_type=mode)[0]
        assert not np.array_equal(change,narrowed) and np.array_equal(np.asarray(change)[~mask],np.asarray(pic)[~mask])
        print(mode,'different inner rect changes restoration, outer only clips. Protected area unchanged.',flush=True)
    return cut

def test_window(base,path,r):
    errors=[]
    def launch():
        nonlocal root,ed
        root=tk.Tk()
        root.attributes('-alpha',0.)
        root.report_callback_exception=lambda *e:(errors.append(e),traceback.print_exception(*e))
        ed=api.Editor(root,block_type='edge')
        root.geometry('880x580')
        root.update()
        ed.load(path)
        wait()
    def wait():
        start=time.monotonic()
        while True:
            root.update()
            if errors or time.monotonic()-start>25:raise RuntimeError(errors)
            if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer):return
            time.sleep(.01)
    def current():return ed.regions[0]
    def event(p):
        x,y=ed.screen(np.asarray(p))
        return SimpleNamespace(x=round(x),y=round(y),state=0)
    def key(k,s=0):
        ed.key(SimpleNamespace(keysym=k,state=s,widget=ed.canvas))
    def drag(start,delta,name):
        e=event(start)
        m=ed.hit(e)
        assert m and m[0]==name,(m,name)
        ed.down(e)
        ed.motion(event(np.asarray(start)+delta))
        assert ed.drag.get('candidate') and not ed.drag.get('invalid')
        ed.up(event(np.asarray(start)+delta))
        assert not ed.drag
    def check_guide():
        ids=ed.canvas.find_withtag('inner_guide')
        assert len(ids)==2
        assert ed.canvas.itemcget(ids[-1],'dash') and ed.canvas.itemcget(ids[-1],'outline')=='#24d49c'
        assert np.allclose(ed.canvas.coords(ids[-1]),ed.screen(np.asarray(frames.inner(current()))).ravel())
        expected=frames.points(current(),ed.target)
        assert len(ed.canvas.find_withtag('corner'))==len(expected)
    ed=root=None
    launch()
    ed.commit((r,),0)
    ed.fit(r)
    wait()
    for b in [*ed.targets.values(),ed.buttons['step'],ed.buttons['left'],ed.buttons['right'],
              ed.slider,ed.buttons['fine'],*ed.typebar.surface_buttons.values(),ed.list]:
        print(b,b.winfo_width(),b.winfo_height(),flush=True)
        assert b.winfo_ismapped() and b.winfo_height()>=10
    ed.fit()
    check_guide()
    ed.fit(r)
    drag(r.outline()[0],[3.,1.],'vertex')
    assert current().vertices and current().rect()==r.rect()
    check_guide()
    ed.targets['outer'].invoke()
    q=np.asarray(current().outline())
    ed.double(event((q[1]+q[2])*.5))
    assert len(current().vertices)==5 and current().independent
    drag(current().vertices[2],[-3.,-8.],'vertex')
    assert current().rect()==r.rect()
    check_guide()
    v=current().vertices
    key('i')
    assert ed.target=='inner'
    drag(frames.inner(current())[0],[-3.,1.],'vertex')
    assert current().outline()==v and current().rect()!=r.rect()
    check_guide()
    old=current()
    mid=old.point(1,0)
    ed.double(event(mid))
    assert len(current().inner_vertices)==5 and current().outline()==v
    check_guide()
    ed.right_down(event(mid))
    assert len(current().inner_vertices)==4 and current().outline()==v
    ed.history(False)
    ed.history(False)
    assert old==current()
    drag(mid,[1.,-4.],'edge')
    assert current().outline()==v and current().rect()!=old.rect()
    drag(current().center(),[2.,3.],'move')
    old=current()
    key('right',1)
    assert np.isclose(current().x,old.x+.1) and current().outline()==v
    ed.set_step(.25)
    ed.buttons['right'].invoke()
    assert np.isclose(current().angle,old.angle+.25) and current().outline()==v
    old=current()
    ed.history(False)
    assert np.isclose(current().angle,old.angle-.25)
    ed.history(True)
    assert current()==old
    key('o')
    ed.buttons['left'].invoke()
    assert current().rect()==old.rect() and current().outline()!=v
    saved=current()
    ed.right_down(event(saved.vertices[2]))
    assert len(current().outline())==4 and current().rect()==saved.rect()
    ed.history(False)
    assert current()==saved
    drag(saved.center(),[1.,-2.],'move')
    assert current().rect()==saved.rect() and current().outline()!=saved.outline()
    key('g')
    prev=current()
    key('down')
    assert current().y==prev.y+1 and np.allclose(np.asarray(current().outline())-prev.outline(),[0,1])
    check_guide()
    key('i')
    before_poly=current()
    ed.buttons['reset'].invoke()
    assert len(current().inner_vertices)==4
    drag(current().inner_vertices[0],[-1.,2.],'vertex')
    assert current().inner_vertices[1:]==frames.inner(before_poly)[1:]
    assert current().outline()==before_poly.outline()
    ed.buttons['reset'].invoke()
    assert current()==before_poly
    edge=before_poly.point(0,1.)
    ed.double(event(edge))
    assert len(current().inner_vertices)==5
    drag(current().inner_vertices[3],[6.,.5],'vertex')
    assert current().outline()==before_poly.outline()
    check_guide()
    saved=current()
    key('i')
    ed.buttons['right'].invoke()
    assert current().inner_vertices!=saved.inner_vertices and current().outline()==saved.outline()
    rotated=current()
    key('o')
    key('left')
    assert current().inner_vertices==rotated.inner_vertices and current().outline()!=rotated.outline()
    key('g')
    key('down')
    assert np.allclose(np.asarray(current().inner_vertices)-rotated.inner_vertices,[0,1])
    final=current()
    ed.reset_shape()
    assert current().inner_vertices==final.inner_vertices and len(current().vertices)==4
    ed.history(False)
    assert current()==final
    wait()
    assert np.array_equal(ed.last_result,repair.restore(ed.im,ed.regions,algorithm=ed.algorithm,
                          surface=ed.surface,block_type=ed.block_type)[0])
    ed.close()
    launch()
    assert current()==final and len(current().inner_vertices)==5 and len(current().vertices)==5
    ed.sel=0
    ed.select_ui()
    ed.fit(current())
    check_guide()
    ed.close()
    print('canvas guides, handle selection, min window, add/delete, keys, rotation, undo/redo, preview and reopen OK',flush=True)
    return final

def exports(base,source,pic,r,exe):
    one=source/'p1.png'
    doc=annotations.snapshot(api,pic,(r,),(),cb.digest(one))
    entry={p.name:doc for p in source.iterdir()}
    seed=cb.Batch.create(source,base/'batch',block_type='edge',marks=entry)
    seed.run(api,workers=2)
    batches=[seed]
    if exe:
        for kind in ('uniform','edge'):
            dest=base/kind
            subprocess.run([exe,'--export',source,'--marks',seed.root/'batch.json','--block-type',kind,
                           '--format','png','-j','2','-o',dest],check=True,timeout=60,creationflags=subprocess.CREATE_NO_WINDOW)
            batches.append(cb.Batch.load(dest))
    for job in batches:
        for i in range(2):
            im,regs=job.open_page(api,i)
            assert regs==(r,)
            truth=repair.restore(im,[r],block_type=job.block_type,surface=job.surface,
                                 algorithm=algorithms.default(job.surface,job.book_color))[0]
            with Image.open(job.paths(i)['clean.'+job.fmt]) as fx:assert np.array_equal(fx,truth)
            with Image.open(job.paths(i)['mask.png']) as m:assert np.array_equal(m,poly.mask(im.size,[r]))
    print('batch JSON, mask and decoded result OK',len(batches),flush=True)

def test(base,exe):
    os.environ['MANGADECENSOR_PREFS_DIR']=str(base/'prefs')
    source=base/'source'
    source.mkdir()
    pic=pattern(1)
    for n in range(1,3):pic.save(source/f'p{n}.png')
    r=allow_rim(api.Region(148.5,353.5,155.,37.,90.,override=.775))
    test_geometry(r,pic)
    pixels(pic,r)
    with patch.object(api.messagebox,'showerror',side_effect=AssertionError):
        final=test_window(base,source/'p1.png',r)
    exports(base,source,pic,final,exe)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp),Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)

