"""Exposure consensus, line protection, grain matching and one-pass review."""
from unittest.mock import patch
from dataclasses import replace

import numpy as np
from PIL import Image
import clean_beta as app
import engine55, flat_detail, flat_restore, flat_review, repair
from rim_geometry import Contour


def exposure(target=.56, manual=False, mixed=False, duplicate=False):
    raw=np.full((188,192),210.)
    boxes=[app.Region(96.,25.+43*i,130.,22.,0.) for i in range(4)]
    for i,box in enumerate(boxes):
        raw*=1.-(target if i==0 else .56)*engine55.geometry(raw.shape,box.rect())[2]
    im=Image.fromarray(np.rint(raw).astype('uint8'))
    if manual:
        boxes[0]=replace(boxes[0],override=.42)
    if mixed:
        boxes[-1]=replace(boxes[-1],override=.52)
    if duplicate:
        boxes[-1]=boxes[-2]
    with patch('restoration.sampling.opacity_prior',side_effect=[(.48,0)]+[(.56,100)]*3):
        return repair.restore(im,boxes,algorithm='flat')[1][0]


def detail():
    shape=(105,163)
    box=app.Region(81.,52.,135.,37.,14.,override=.55)
    sides,_,cov=engine55.geometry(shape,box.rect())
    d=np.minimum.reduce(sides)
    truth=np.full(shape,205.)
    truth[:,76:78]=116.
    guard=flat_detail.lines(truth,d,3.)
    assert guard[:,76:78].all() and not guard[:,:74].any()
    rng=np.random.default_rng(7547)
    src=205.+rng.normal(0.,3.,shape)
    raw=src*(1.-.55*cov)
    report={}
    mask=(d>6.)
    after=flat_restore.refine(raw,src,cov,d,.55,report,cov>0)
    with patch('flat_detail.match',return_value=(1.,None)):
        old=flat_restore.refine(raw,src,cov,d,.55,{},cov>0)
    assert 2.5<report['flat_noise_outside']<3.5
    assert np.std(old[mask])<np.std(after[mask])<=np.std(src[mask])+.01
    assert np.std(after[mask])>2.25
    # A paired halo with known ground truth and a half-corrected first pass.
    contour=Contour(shape,np.s_[0:105,0:163],box.rect(),None)
    raw=truth*(1.-.55*cov+.041*np.exp(-.5*((d+.77)/.41)**2)
               -.055*np.exp(-.5*((d-1.02)/.43)**2))
    base=raw/(1.-.55*cov)
    partial=.5*(base+truth)
    allow=(cov>0)&~guard
    out=flat_review.refine(raw,base,partial,.55,contour,allow,report)
    assert np.abs(out-truth).sum()<np.abs(partial-truth).sum()
    assert np.array_equal(out[~allow],partial[~allow])
    assert np.array_equal(flat_review.refine(raw,base,truth,.55,contour,allow,{}),truth)


if __name__=='__main__':
    strong=exposure()
    assert strong['flat_meter_reason']=='adjusted' and abs(strong['flat_meter_after']-.56)<.005
    assert exposure(.48)['flat_meter_reason']=='conflict'
    assert exposure(manual=True)['flat_meter_after']==.42
    assert exposure(mixed=True)['flat_meter_reason']=='insufficient'
    assert exposure(duplicate=True)['flat_meter_reason']=='insufficient'
    detail()
    print('Flat adaptive checks passed')
