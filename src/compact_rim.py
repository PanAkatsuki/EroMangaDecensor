"""Share a verified dot pattern across short edges of a compact contour."""
import numpy as np
from local_screen import unit


def short(side,period):
    # A regular window needs both flanks and enough length for four periods.
    return (np.ptp(side.t)<max(12.,4.*period) or
            min((side.d< -1.55).sum(),(side.d>2.45).sum())<16)


def _fit(sides,pixels,grid):
    """Fit two shared waves and a separate intercept per face, excluding the rim."""
    x,y,d=[np.concatenate([getattr(s,k) for s in sides]) for k in ('x','y','d')]
    a=pixels[y,x].astype(float)
    face=np.repeat(np.arange(len(sides)),[len(s.t) for s in sides])
    phase=2.*np.pi*np.column_stack((x,y))@np.asarray(grid.waves).T
    basis=np.column_stack((np.cos(phase),np.sin(phase)))
    design=np.column_stack((np.eye(len(sides))[face],basis))
    # Leave the inner shoulder out of the fit even on very small boxes.
    outer=(d< -1.55)&(a>72.)
    inner=(d>2.35)&(a>72.)
    ref=outer|inner
    # Base the required share on geometric capacity, before excluding ink.
    capacity=int(np.sum(d>2.35))
    budget=int(np.clip(np.ceil(.28*capacity),max(5,np.ceil(.5*grid.period**2)),16))
    if inner.sum()<budget or outer.sum()<3*design.shape[1]:
        return
    weights=ref.astype(float)
    ridge=np.diag([.001]*len(sides)+[1.]*4)
    for _ in range(5):
        coef=np.linalg.solve(design.T@(weights[:,None]*design)+ridge,design.T@(weights*a))
        err=a-design@coef
        weights=ref/(1.+(err/34.)**2)
    wave=basis@coef[-4:]
    noise=max(2.,1.48*np.median(abs(err[outer])))
    if noise>36. or np.std(wave[outer])<max(5.,.56*noise):
        return
    # Validate the phase independently on multiple flanks. Reject a pattern
    # which only describes one side or has no compatible interior samples.
    trusted=[]
    for k in range(len(sides)):
        sel=(face==k)&outer
        good=sel&(abs(err)<max(15.,2.1*noise))
        if good.sum()<max(6,.52*sel.sum()):
            continue
        q=wave[good]-wave[good].mean()
        if q@q>25.*len(q) and q@(a[good]-a[good].mean())>.35*(q@q):
            trusted.append(k)
    if len(trusted)<2:
        return
    inner &= np.isin(face,trusted)&(abs(err)<max(20.,2.4*noise))
    if inner.sum()<budget:
        return
    levels=coef[:len(sides)]
    # Similar backings can stabilize each other. Distinct backgrounds and
    # sides dominated by ink must never set a neighboring side's tone.
    result={}
    for k in trusted:
        same=np.abs(levels[trusted]-levels[k])<max(7.,.65*noise)
        base=.75*levels[k]+.25*np.median(levels[trusted][same])
        sel=face==k
        result[sides[k].index]=(base,wave[sel],noise)
    return result


def _piece(t,d,a,wave,base,scatter):
    """None marks missing samples, zero denotes a tested but rejected profile."""
    outer=d< -1.55
    inner=d>2.35
    span=np.ptp(t)
    if outer.sum()<max(6.,1.35*span) or inner.sum()<max(2.,.32*span):
        return
    err=a-np.clip(base+wave,0.,255.)
    consistent=(a>65.)&(np.abs(err)<max(25.,2.6*scatter))
    nearby=outer&consistent
    deep=inner&consistent
    if nearby.sum()<max(6,.70*outer.sum()) or deep.sum()<max(2,.55*inner.sum()):
        return
    local=np.median(err[nearby])
    noise=max(2.,1.48*np.median(abs(err[nearby]-local)))
    if abs(local)>max(10.,.75*scatter) or abs(np.median(err[deep])-local)>max(15.,1.6*noise):
        return
    # Use local DC, retaining the phase measured from the whole contour.
    expected=np.clip(base+wave+.55*local,0.,255.)
    residual=a-expected
    safe=(a>68.)&(expected>78.)&(abs(residual)<max(46.,3.2*noise))
    core=(d>=-.70)&(d<.77)
    tail=(d>=.88)&(d<2.15)
    m,n=core&safe,tail&safe
    if m.sum()<max(5,.72*core.sum()) or n.sum()<max(4,.65*tail.sum()):
        return
    if min(np.ptp(t[m]),np.ptp(t[n]))<max(2.,.45*span):
        return
    center,shoulder=residual[m].mean(),residual[n].mean()
    scale=max(noise,.8*scatter)*np.sqrt(1./m.sum()+1./n.sum())
    if (center*shoulder>=0. or abs(center-shoulder)<max(10.,3.2*scale)
            or min(abs(center),abs(shoulder))<max(2.5,.55*scale)):
        return 0.
    # A single ink crossing, bright spot or natural step is insufficient.
    if min(np.mean(residual[m]*center>0),np.mean(residual[n]*shoulder>0))<.6:
        return 0.
    # A single outlier cannot authorize its entire side. Verify the sign
    # of the bright/dark difference on both halves of the window.
    for half in (t<=.5*(t.min()+t.max()),t>.5*(t.min()+t.max())):
        left,right=m&half,n&half
        if not left.any() or not right.any():
            return 0.
        gap=residual[left].mean()-residual[right].mean()
        if gap*np.sign(center)<.22*abs(center-shoulder):
            return 0.
    # The center must straddle the contour. A one-sided mark is more
    # likely a real tonal transition than an inversion fringe.
    for front in (m&(d<0.),m&(d>=0.)):
        if not front.any() or residual[front].mean()*np.sign(center)<.18*abs(center):
            return 0.
    if max(abs(center),abs(shoulder))>40.:
        return 0.
    weight=.48+.31*unit((abs(center-shoulder)/scale-2.35)/2.5)
    shift=(np.clip(center,-24.,24.)*unit((.97-abs(d))/.56)+
           np.clip(shoulder,-18.,18.)*unit((.79-abs(d-1.58))/.48))
    shift*=weight*safe*unit((a-68.)/40.)
    return -np.sign(residual)*np.minimum(abs(residual),np.maximum(0.,np.sign(residual)*shift))


def proposals(pixels,contour,grid,short_sides):
    """Return one candidate per eligible edge and explicit sample diagnostics."""
    sides=contour.sides
    p=grid.period
    result={}
    if (not short_sides or not 3<=len(sides)<=8 or len(sides)!=contour.count
            or max(s.length for s in sides)>max(22.,8.*p)):
        return result,0,0,0
    fit=_fit(sides,pixels,grid)
    if fit is None:
        return result,len(short_sides),0,0
    tested=passed=0
    for s in short_sides:
        if s.index not in fit or np.ptp(s.t)<max(3.,1.15*p):
            continue
        base,wave,noise=fit[s.index]
        a=pixels[s.y,s.x].astype(float)
        width=min(np.ptp(s.t),max(6.,2.25*p))
        centers=np.linspace(s.t[0]+width/2.,s.t[-1]-width/2.,
                            1+int(np.ceil(2.*(np.ptp(s.t)-width)/width)))
        total=np.zeros_like(s.t)
        mass=np.zeros_like(s.t)
        for center in centers:
            use=abs(s.t-center)<=width/2.+1.e-6
            step=_piece(s.t[use],s.d[use],a[use],wave[use],base,noise)
            if step is None:
                continue
            tested+=1
            if not np.any(step):
                continue
            passed+=1
            taper=.15+.85*unit(1.-2.*abs(s.t[use]-center)/width)
            total[use]+=step*taper
            mass[use]+=taper
        if np.any(mass):
            result[s.index]=total/np.maximum(.45,mass)*unit((s.end-1.25)/1.6)
    return result,len(short_sides),tested,passed
