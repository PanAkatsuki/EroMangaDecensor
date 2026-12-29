"""可选检测、整本标注导入、手调优先、暂停续跑与异常输入。使用合成图。"""
from pathlib import Path
import os,sys,json,tempfile,threading,shutil,subprocess
from unittest.mock import patch
import numpy as np
from PIL import Image
import annotations,clean_beta as api,clean_batch as cb
from test_recovery import pattern

def counts(job):
    assert all(p['status'] in cb.DONE for p in job.pages),[p.get('note') for p in job.pages]
    return [p['count'] for p in job.pages]

def test(root,exe=None):
    src=root/'测试原图'
    src.mkdir()
    for i in range(5):pattern(1).save(src/f'{i}.png')
    names=cb.files_in(src,False)
    before={p:cb.digest(p) for p in src.iterdir()}
    reg=api.Region(148,351,153,36,90,override=.72)
    poly=reg.reshape([tuple(reg.point(u,v)) for u,v in [(-1,-1),(1,-1),(1,1),(0,1),(0,0),(-1,.5)]])
    docs={}
    for i,regs in enumerate(((poly,),(),(reg,),(reg,))):
        docs[names[i]]=annotations.snapshot(api,pattern(1),regs,(),before[src/names[i]])
    with patch.object(api,'detect_page',side_effect=AssertionError('不应自动检测')):
        old=cb.Batch.create(src,root/'原批次',names=names[:4],marks=docs,fmt='png')
        old.run(api,workers=1)
        assert counts(old)==[1,0,1,1]
        oldhashes={f:cb.digest(f) for f in old.root.rglob('*') if f.is_file()}
        moved=root/'另一位置'
        shutil.copytree(src,moved)
        pattern(0).save(moved/names[2])
        data,errors=annotations.load_book(api,moved,names,old.root/'batch.json')
        assert len(data)==3 and names[2] in errors and names[4] not in data
        new=cb.Batch.create(moved,root/'不检测',marks=old.root/'batch.json')
        new.run(api,workers=1)
        assert counts(new)==[1,0,0,1,0]
        assert not new.auto_detect
        assert new.open_page(api,0)[1]==(poly,)
        for i in (1,2,4):
            with Image.open(new.paths(i)['clean.webp']) as output:
                assert np.array_equal(output,api.open_rgb(new.original(i)))
        reloaded,_=annotations.load_book(api,moved,names,new.root/'batch.json')
        assert names[1] in reloaded and names[2] not in reloaded and names[4] not in reloaded
        print('manual polygon, zero-box, moved source, hash mismatch and blank pages OK',flush=True)
    job=cb.Batch.create(moved,root/'按需检测',marks=data,auto_detect=True)
    stop=threading.Event()
    def pause(event,i,n,total):
        if event=='page' and n==1:stop.set()
    job.run(api,stop,pause,workers=1)
    assert job.pages[0]['status'] in cb.DONE and job.pages[1]['status']=='pending'
    assert all(cb.digest(f)==h for f,h in oldhashes.items())
    job=cb.Batch.load(job.root)
    assert job.auto_detect
    job.run(api,workers=2)
    assert counts(job)==[1,0,3,1,3],counts(job)
    assert job.open_page(api,0)[1]==(poly,)
    print('parallel resume detects only unannotated pages OK',flush=True)
    if exe:
        for detect in (False,True):
            dest=root/('exe'+str(detect))
            cmd=[str(exe),'--export',str(moved),'--marks',str(old.root/'batch.json'),'--block-type','uniform','-j','2','-o',str(dest)]
            if detect:cmd.append('--auto-detect')
            subprocess.run(cmd,creationflags=subprocess.CREATE_NO_WINDOW,timeout=65,check=True)
            frozen=cb.Batch.load(dest)
            assert frozen.auto_detect==detect
            assert counts(frozen)==([1,0,3,1,3] if detect else [1,0,0,1,0])
            assert frozen.open_page(api,0)[1]==(poly,)
            print('EXE import auto_detect',detect,'OK',flush=True)
    # 只在合成测试目录中制造被更改的旧标注。
    old.paths(0)['detections.json'].write_text('{}','utf8')
    data,errors=annotations.load_book(api,src,names,old.root)
    assert names[0] in errors and len(data)==3
    paused=cb.Batch.create(src,root/'中断恢复',marks=data,auto_detect=False)
    old.root.rename(root/'已移动的旧目录')
    paused=cb.Batch.load(paused.root)
    paused.run(api,workers=2)
    assert counts(paused)==[0,0,1,1,0]
    assert all(cb.digest(p)==h for p,h in before.items())
    changed=cb.Batch.create(src,root/'原图变动',marks=data,auto_detect=True)
    pattern(0).save(src/names[2])
    changed.input_entry(3)[0].write_text('{}','utf8')
    changed.run(api,workers=2)
    assert [p['status']=='error' for p in changed.pages]==[False,False,True,True,False]
    for i in (2,3):
        assert not any(f.exists() for f in changed.paths(i).values())
    print('changed old marks, moved old batch, post-import file changes, input integrity OK',flush=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as directory:
        os.environ['MANGADECENSOR_PREFS_DIR']=directory+'/prefs'
        test(Path(directory),Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)

