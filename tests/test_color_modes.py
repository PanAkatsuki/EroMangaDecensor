"""黑白、彩色混用。分别覆盖旧标注、同页合成、批量默认、断点续跑和复核。"""
from pathlib import Path
from dataclasses import replace
import tempfile,os,threading,json
import numpy as np
from PIL import Image
import clean_beta as api,clean_batch as cb,annotations,repair,bookmode,polyshape,algorithms
from test_color import sample

def fixture():
    im,r,*_=sample()
    a=np.asarray(im).copy()
    a[132:,:,:]=205
    a[148:168,89:231,:]=106
    a[80:114,35:50,:]=113
    items=(api.Region(160.,158.,142.,20.,override=.48,color_override=False),
           replace(r,book_color=False,color_override=True),
           api.Region(42.5,97,34,15,90,override=.44))
    return Image.fromarray(a),items

def check():
    im,items=fixture()
    result,notes=repair.restore(im,items,block_type='uniform')
    masks=[np.array(polyshape.mask(im.size,(r,)))>0 for r in items]
    assert [n['algorithm']=='color' for n in notes]==[False,True,False]
    expected=np.asarray(im).copy()
    for r,m in zip(items,masks):
        solo=np.asarray(repair.restore(im,(r,),block_type='uniform')[0])
        expected[m]=solo[m]
    assert np.array_equal(result,expected)
    reverse,_=repair.restore(im,items[::-1],block_type='uniform')
    assert np.array_equal(reverse,result)
    # 两个不同模式的重叠框只写回一份结果，禁止再次对成品反算。
    mono=replace(items[1],x=145.,override=.51,color_override=False)
    rgb=items[1]
    overlap=np.asarray(repair.restore(im,(rgb,mono),block_type='uniform')[0])
    def identical(other):return np.all(overlap==np.asarray(other),axis=2)
    assert np.all(identical(im)|identical(repair.restore(im,(rgb,))[0])|identical(repair.restore(im,(mono,),block_type='uniform')[0]))
    old=annotations.snapshot(api,im,(rgb,),(),'sample')
    old.pop('book_color')
    old.pop('plan',None)
    old['detections'][0].pop('plan_override',None)
    old['detections'][0].pop('color_override')
    old['version']='MangaDecensor v1.20'
    old['color_page']=True
    oldbox=api.decode_marks(old,im.size)[0]
    assert oldbox.color_override is True and oldbox.color_page
    old['color_page']=False
    assert api.decode_marks(old,im.size)[0].color_override is None
    bad=annotations.snapshot(api,im,items,(),'sample')
    bad['detections'][0]['color_override']=0
    try:api.decode_marks(bad,im.size)
    except ValueError:pass
    else:raise AssertionError('Color override must be boolean or null')
    print('Mixed overlap, independent pixels, legacy annotations OK',flush=True)

def batch(base):
    im,items=fixture()
    folder=base/'mixed'
    folder.mkdir()
    marks={}
    for i in range(3):
        path=folder/f'0{i}.png'
        im.save(path)
        marks[path.name]=annotations.snapshot(api,im,items,(),cb.digest(path))
    job=cb.Batch.create(folder,base/'batch',marks=marks,book_color=True,fmt='png')
    pause=threading.Event()
    job.run(api,pause,lambda event,*args:pause.set() if event=='page' else None,workers=1)
    assert job.pages[1]['status']=='pending'
    job=cb.Batch.load(job.root)
    assert job.book_color
    job.run(api,workers=2)
    def verify(j):
        bound=algorithms.bind(items,j.surface,j.book_color)
        ref,_=repair.restore(im,bound,block_type='uniform',algorithm=algorithms.default(j.surface,j.book_color),surface=j.surface)
        for i,page in enumerate(j.pages):
            assert page['status'] in cb.DONE,page
            paths=j.paths(i)
            doc=json.loads(paths['detections.json'].read_text('utf8'))
            assert doc['book_color']==j.book_color and api.decode_marks(doc,im.size)==bound
            assert [n['algorithm']=='color' for n in doc['detections']]==[False,True,j.book_color]
            with Image.open(paths['clean.png']) as result:assert np.array_equal(result.convert('RGB'),ref)
    verify(job)
    source,bound=job.open_page(api,0)
    job.manual(api,0,source,bound)
    verify(job)
    new=cb.Batch.create(folder,base/'other',marks=job.root/'batch.json',book_color=False,fmt='png')
    new.run(api,workers=1)
    verify(new)
    print('Book color, mixed single and parallel export, update and resume OK',flush=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        os.environ['MANGADECENSOR_PREFS_DIR']=t
        check()
        batch(Path(t))
