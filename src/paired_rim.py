"""Check narrow halftone strips using the available screen samples."""
import cv2
import numpy as np
from local_screen import unit, _depth


def candidate(pixels,active,grid,bar,keep,alpha,report):
    length,thickness = max(bar[3:]),min(bar[3:])
    period = grid.period
    # Leave a usable interval between the two edge profiles. A strip
    # with a wide, well sampled interior belongs to the normal path.
    if not max(6.5,2.15*period)<=thickness<4.25*period:
        return False
    if length<max(23.,2.8*thickness) or not .18<alpha<.8:
        return False
    if grid.votes<max(5,.32*grid.windows):
        return False
    d = _depth(pixels.shape,bar)[keep]
    inside = (active[keep]>0.)&(pixels[keep]>145.)
    if np.count_nonzero(inside&(d>1.25))<72:
        return False
    # Discard one period on each side. The illuminated area left over,
    # divided by the usable length and pitch, estimates rows of dots.
    core = np.count_nonzero(inside&(d>period))
    rows = core/(period*(length-2.*period))
    if rows>=1.45:
        return False
    report.update(strip_candidate=True,strip_core_samples=int(core),strip_core_rows=round(rows,3))
    return True


def _continues(image,side,offset,grid,valid):
    """Veto a line that continues past a tip outside the masked area."""
    nx,ny = side.normal
    for end in (False,True):
        j = -1 if end else 0
        tx,ty = (-ny,nx) if end else (ny,-nx)
        stop = side.length-side.t[j] if end else side.t[j]
        cx = side.x[j]+.5-side.d[j]*nx-stop*tx
        cy = side.y[j]+.5-side.d[j]*ny-stop*ty
        yy,xx = np.mgrid[int(cy)-12:int(cy)+13,int(cx)-12:int(cx)+13]
        ok = (yy>=0)&(xx>=0)&(yy<image.shape[0])&(xx<image.shape[1])
        y,x = yy[ok],xx[ok]
        t = (x+.5-cx)*tx+(y+.5-cy)*ty
        d = (x+.5-cx)*nx+(y+.5-cy)*ny-offset
        q = valid[y,x]&(abs(d)<3.2)&(t< -2.)&(t> -9.5)
        if q.sum()<32:
            continue
        z = d[q]
        model = [np.ones_like(z),z,t[q],np.exp(-.5*(z/.65)**2)]
        for fx,fy in grid.waves:
            angle = 2.*np.pi*(fx*x[q]+fy*y[q])
            model.extend((np.cos(angle),np.sin(angle)))
        design = np.column_stack(model)
        obs = image[y[q],x[q]]
        coef = np.linalg.lstsq(design,obs,rcond=None)[0]
        if -coef[3]>max(7.,1.3*np.std(obs-design@coef)):
            return True
    return False


def fit_side(image,side,shift,grid,*,recenter=True):
    # Estimate the slow tone trend along the edge and the two measured
    # screen waves at the same time as a compact, subpixel brightness dip.
    depth = side.d-shift
    select = (abs(depth)<3.3)&(side.end>1.7)
    t,d,x,y = [a[select] for a in (side.t,depth,side.x,side.y)]
    if len(t)<94:
        return
    src = image[y,x]
    spacing = max(5.5,grid.period*2.,side.length/16.)
    knots = np.arange(0.,side.length+spacing,spacing)
    basis = [np.maximum(0.,1.-np.abs(t-k)/spacing) for k in knots]
    basis.append(d)
    for fx,fy in grid.waves:
        phi = (2.*np.pi)*(fx*x+fy*y)
        basis.extend((np.cos(phi),np.sin(phi)))
    # Give the background slope and any persistent step separate terms.
    # Regularization prevents them from absorbing the subpixel shift.
    basis.append(unit(d+.5))
    width = .65
    shape = np.exp(-.5*(d/width)**2)
    basis.extend((-shape,-shape*d/width))
    design = np.column_stack(basis)
    weight = unit((src-136.)/48.)
    penalty = np.eye(len(basis))*.01
    penalty[len(knots),len(knots)] = 4.
    penalty[-3,-3] = 8.
    weights = weight.copy()
    if np.count_nonzero(weight>.5)<.45*len(t):
        return
    for _ in range(4):
        normal = design.T*weights
        beta = np.linalg.solve(normal@design+penalty,normal@src)
        error = src-design@beta
        weights = weight/(1.+(error/20.)**2)
    center = np.clip(width*beta[-1]/max(1.,beta[-2]),-.40,.40)
    diff = design[:,:-2]@beta[:-2]-src
    noise = np.sqrt(weights@(error**2)/max(weights.sum(),1.))
    peak = beta[-2]
    if not max(7.,.68*noise)<peak<34. or noise>18.:
        return
    if abs(beta[-1])>.82*peak:
        # The first derivative indicates a shifted dip. Refit once at
        # the measured subpixel offset, never by resizing the box.
        if not recenter or abs(beta[-1])>1.35*peak:
            return
        return fit_side(image,side,shift+center,grid,recenter=False)
    core = abs(d-center)<.62
    halves = []
    for group in (t<side.length/2.,t>=side.length/2.):
        q = core&group
        mass = weights[q].sum()
        if mass<3. or (weights[q]@diff[q])/mass<max(3.,.30*peak):
            return
        halves.append(float((weights[q]@diff[q])/mass))
    # Require a broad dip on both flanks to reject strokes and steps.
    for half in (d<0.,d>=0.):
        near = (abs(d)<1.15)&half
        mass = weights[near].sum()
        if mass<4. or weights[near]@diff[near]<.18*peak*mass:
            return
    # A horizontal edge can fall midway between two rows. In that
    # case both rows are in the core and neither is a separate shoulder.
    shoulder = (abs(d-center)>.42)&(abs(d-center)<1.12)
    expected = np.exp(-.5*((d[shoulder]-center)/width)**2)
    if weights[shoulder].sum()<5. or weights[shoulder]@diff[shoulder]<.65*peak*(weights[shoulder]@expected):
        return
    good = core&(weight>.5)
    if good.sum()<8 or np.mean(diff[good]>3.)<.57:
        return
    # Interleaved samples must agree before a single side is trusted.
    independent = peak>max(9.,1.10*noise)
    for split in (np.floor(t)%2==0,np.floor(t)%2==1):
        q = core&split
        mass = weights[q].sum()
        if mass<4. or weights[q]@diff[q]<mass*max(4.,.4*peak):
            independent = False
    return shift+center,peak,independent,halves


def _screen(src,grid,depth,valid):
    import adaptive_screen
    from narrow_screen import _phasors
    inside = valid&(depth>1.25)&(src>145.)
    outside = valid&(depth< -1.8)&(depth> -max(7.,2.*grid.period))&(src>145.)
    if min(inside.sum(),outside.sum())<72:
        return
    detail = src-adaptive_screen._blur(src,grid.period)
    a,b = (_phasors(detail,q,grid) for q in (inside,outside))
    if min(abs(a))<4. or min(abs(b))<4.:
        return
    ratio = a/b
    if min(abs(ratio))<.52 or max(abs(ratio))>1.65 or min(np.cos(np.angle(ratio)))<.90:
        return
    # A crossing stroke or a smooth shadow can increase the apparent
    # scatter. Check the residual after subtracting the exterior waves,
    # keeping a one-pixel safety margin around dark ink.
    y,x = np.ogrid[:src.shape[0],:src.shape[1]]
    clean = src.copy()
    for (fx,fy),c in zip(grid.waves,b):
        clean -= (c*np.exp(2j*np.pi*(fx*x+fy*y))).real
    jitter = abs(clean-cv2.GaussianBlur(clean,(3,3),.85))
    safe = cv2.erode((src>130.).astype('uint8'),None)>0
    core = jitter[inside&safe]
    ref = jitter[outside&safe]
    if min(core.size,ref.size)<36 or np.median(core)<max(2.15,np.median(ref)+1.1):
        return
    return detail,inside,outside


def _texture(pixels,active,grid,depth,valid,bar,keep,alpha,report,limit):
    import phase_screen
    from phase_regular import _directions, _scatter
    src = pixels.astype('f',copy=False)
    screen = _screen(src,grid,depth,valid)
    if screen is None:
        return pixels
    detail,inside,outside = screen
    axes = _directions(phase_screen.offsets(grid,lite=True))
    if len(axes)!=2:
        return pixels
    coeff = phase_screen._measure(src,grid,outside,.55,True,lite=True)[2]
    for axis in axes:
        a = _scatter(detail,coeff,axis,inside,min_pairs=18)
        b = _scatter(detail,coeff,axis,outside,min_pairs=18)
        if a is None:
            # A full step can exceed the available interior depth. Test
            # matched pairs across the rim instead of rounding the period.
            dx,dy = axis[:2]
            shift = phase_screen._shift
            matches = outside&(shift(inside,dx,dy)|shift(inside,-dx,-dy))
            a = _scatter(detail,coeff,axis,inside|matches,min_pairs=24)
        if b is None:
            outer = valid&(depth< -1.8)&(depth> -4.*grid.period)&(src>145.)
            b = _scatter(detail,coeff,axis,outer,min_pairs=24)
        if a is None or b is None or a<max(5.,b*1.42,b+2.):
            return pixels
    info = dict(report)
    smooth = phase_screen.refine(pixels,active,[grid],bar,keep,alpha,limit,info,
                                 continuous=True,lite=True,verified_strip=True)
    delta = np.clip(smooth-pixels,-14.,14.)*unit((pixels-112.)/68.)
    result = pixels+delta
    changed = np.rint(result)!=np.rint(pixels)
    if changed.sum()<8:
        return pixels
    report.update(phase_grids=info['phase_grids'],phase_pixels=int(changed.sum()),
                  strip_phase_pixels=int(changed.sum()),
                  phase_rim_pixels=int(np.count_nonzero(changed&(depth<3.))))
    return result


def refine(pixels,active,grid,contour,bar,keep,alpha,report,limit=None,*,reference=None):
    import phase_screen
    filtered = report.get('phase_pixels',0)
    if filtered and reference is None:
        return pixels
    measured = reference if filtered else pixels
    if not candidate(measured,active,grid,bar,keep,alpha,report):
        return pixels
    thickness = min(bar[3:])
    if any(report.get(key) for key in ('white_pixels','paper_edge_pixels','paper_halo_pixels',
            'side_paper_pixels','segment_pixels','phase_edge_pixels')):
        return pixels
    shifts = report.get('edge_fit_px')
    pair = []
    for side in contour.sides:
        if side.length<thickness+.5:
            continue
        shift = shifts[side.index][0] if shifts is not None else 0.
        fit = fit_side(measured,side,shift,grid)
        if fit is not None:
            pair.append((side,*fit))
    if len(pair)!=2 or max(a[2] for a in pair)>3.*min(a[2] for a in pair):
        pair = [a for a in pair if a[3] and not _continues(measured,a[0],a[1],grid,contour.valid)]
    corrected = pixels.copy() if pair else pixels
    for side,offset,peak,independent,halves in pair:
        y,x = side.y,side.x
        distance = side.d-offset
        src = pixels[y,x]
        # Apply a common offset to light and dark dots in the same
        # patch. Strong strokes and the corners keep their original values.
        fade = unit((src-104.)/75.)*unit((side.end-1.25)/1.7)
        fade *= unit((side.d+1.5)/.6)*unit((2.35-abs(distance))/.65)
        fade *= (active[y,x]>0.)&contour.valid[y,x]
        if limit is not None:
            fade *= limit[y,x]
        gain = .95*min(26.,peak)*np.exp(-.5*(distance/.65)**2)
        if len(pair)==1:
            # Taper the correction where part of the edge has weaker support.
            strength = np.clip(np.asarray(halves)/(.88*peak),.35,1.)
            gain *= np.interp(side.t,side.length*np.array([.25,.75]),strength)
        if filtered:
            # Only add the part of the dip not already lifted by the phase filter.
            before = measured[y,x]
            gain = np.maximum(0.,gain-np.maximum(0.,src-before))
            fade *= unit((before-104.)/75.)
        corrected[y,x] = np.minimum(src+gain*fade,255.)
    if pair:
        n = int(np.count_nonzero(np.rint(corrected)!=np.rint(pixels)))
        if n>=10:
            report.update(paired_rim_pixels=n,paired_rim_gain=[round(float(a[2]),2) for a in pair],
                          strip_edge_sides=[a[0].index for a in pair])
        else:
            corrected = pixels
    if filtered:
        if report.get('paired_rim_pixels'):
            report['strip_phase_pixels'] = filtered
        return corrected
    depth = phase_screen._depth(pixels.shape,bar)
    return _texture(corrected,active,grid,depth,contour.valid,bar,keep,alpha,report,limit)
