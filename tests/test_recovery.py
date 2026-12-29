import app_info as product
from pathlib import Path
from dataclasses import replace
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from PIL import Image
import polyshape,repair as rp
here=Path(__file__).resolve().parent.parent
import clean_beta as b,clean_batch as cb
from PIL import ImageDraw
import tempfile, subprocess
def pattern(n):
    pic=Image.new('RGB',(828,810),(236,236,236))
    ink=ImageDraw.Draw(pic)
    for x in (130,245,359):
        ink.rectangle((x,276,x+36,430),fill=('#353535' if n else '#6b6b6b'))
        ink.line((x,290,x+26,425),fill='#0c0c0c',width=3)
    ink.rectangle((489,276,540,430),fill='#020202')
    return pic
def tests():
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        root=Path(tmp)
        src=root/'原图';src.mkdir()
        for n in (0,1):pattern(n).save(src/(str(n)+'.png'))
        hashes={p:cb.digest(p) for p in src.iterdir()}
        pic=pattern(1)
        boxes=b.detect_page(pic)[1]
        assert len(boxes)>=3 and all(x.x<470 for x in boxes)
        assert np.array_equal(pic,rp.restore(pic,[replace(boxes[0],override=0.)])[0])
        for v in ('local','adaptive','v13','classic'):
            r=replace(boxes[0],method=v,override=.773)
            box=r.reshape([tuple(r.point(a,b)) for a,b in [(-1,-1),(1,-1),(1,1),(0,1),(0,-.1),(-1,0)]])
            rd,info=rp.restore(pic,[box])
            assert info[0]['opacity_used']==.773
            cover=np.asarray(polyshape.mask(pic.size,[box]))>0
            assert np.all(np.asarray(pic)[~cover]==np.asarray(rd)[~cover])
            assert np.any(np.asarray(pic)[cover]!=np.asarray(rd)[cover])
            outputs=[]
            if '--exe' in sys.argv:
                exe=here/'dist'/(product.FILE_STEM+'.exe')
                out=root/('exe'+v)
                subprocess.run([exe,'--export','--block-type','edge',src/'1.png','-o',out,'--method',v,'--format','webp'],creationflags=subprocess.CREATE_NO_WINDOW,timeout=50,check=True)
                key=out/'detections.json'
                regs=b.load_marks(key,pic.size)
                assert [r.method for r in regs]==[v]*len(boxes)
                assert np.array_equal(Image.open(out/'clean.webp'),rp.restore(pic,regs)[0])
                print('EXE',v,len(regs),'ok',flush=True)
            else:
                for count,fmt in [(1,'png'),(2,'webp')]:
                    dest=root/(v+str(count))
                    batch=cb.Batch.create(src,dest,fmt=fmt,method=v,block_type="edge",auto_detect=True)
                    batch.run(b,workers=count)
                    job=cb.Batch.load(dest/'batch.json')
                    assert job.method==v
                    images=[]
                    for i,page in enumerate(job.pages):
                        assert page['status'] in cb.DONE,page
                        im,regs=job.open_page(b,i)
                        assert len(regs)>=3 and all(r.method==v for r in regs)
                        img=Image.open(job.paths(i)['clean.'+fmt])
                        assert np.array_equal(img,rp.restore(im,regs)[0])
                        images.append(np.array(img))
                        img.close()
                    outputs.append(images)
                assert all(np.array_equal(i,j) for i,j in zip(*outputs))
                print(v,'serial and parallel exports match, reload ok',flush=True)
        assert all(cb.digest(p)==h for p,h in hashes.items())
if __name__=='__main__':tests()
