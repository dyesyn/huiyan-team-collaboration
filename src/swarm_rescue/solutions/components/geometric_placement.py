"""Independent geometry proposal/coverage experiment, no flight integration.

Only supplied legal four-state grids generate proposals. Structure labels are
candidate families, never a promise of gain. All ranking uses one marginal
wall-value callback; free-space circle overlap carries no charge.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class GeometricProposal:
    cell: tuple
    family: str
    feature: tuple


def boundary_frame(shape, thickness=6):
    """Known ClosedPlayground frame is flush inside the public arena border.

    Integer polygon rasterization includes both endpoints: top/left span 0..6,
    bottom/right span H-6..H-1 / W-6..W-1. Interior partitions touching the
    border end-on remain interior except pixels inside this exact frame.
    """
    h,w=shape;rows,cols=np.indices(shape)
    return (rows<=thickness)|(rows>=h-thickness)|(cols<=thickness)|(cols>=w-thickness)


def proposals(state, reachable, resolution, radius_px, clearance_px=32.):
    """Generate L/T, parallel, thick/group and single-wall candidates locally."""
    state=np.asarray(state);reachable=np.asarray(reachable,bool)
    if state.shape!=reachable.shape:raise ValueError('grid shape mismatch')
    h,w=state.shape;wall=(state==2).astype(np.uint8)
    raw=cv2.HoughLinesP(wall,1,np.pi/180,threshold=4,minLineLength=4,maxLineGap=2)
    lines=[]
    if raw is not None:
        for x1,y1,x2,y2 in np.asarray(raw).reshape(-1,4):
            a=np.array([y1,x1],float);b=np.array([y2,x2],float);length=np.linalg.norm(b-a)
            if length>=4:lines.append((a,b,(b-a)/length,length))
    lines=sorted(lines,key=lambda x:-x[3])[:40]
    out={}
    def add(point,family,feature):
        r,c=np.rint(point).astype(int)
        if 0<=r<h and 0<=c<w and reachable[r,c] and state[r,c]==1:
            key=int(r),int(c),family
            out[key]=GeometricProposal((int(r),int(c)),family,tuple(map(float,feature)))
    stand=max(1.,clearance_px/resolution)
    for a,b,d,length in lines:
        normal=np.array([-d[1],d[0]])
        for f in np.linspace(0,1,5):
            anchor=a+f*(b-a)
            for sign in (-1,1):
                for gap in (stand,stand+1):add(anchor+sign*gap*normal,'straight',anchor)
    for i,(a,b,u,la) in enumerate(lines):
        for c,d,v,lb in lines[i+1:]:
            dot=abs(float(u@v))
            if dot<.35:
                matrix=np.column_stack((u,-v))
                if abs(np.linalg.det(matrix))<1e-6:continue
                ta,tb=np.linalg.solve(matrix,c-a)
                if not (-2<=ta<=la+2 and -2<=tb<=lb+2):continue
                intersection=a+ta*u
                edgea=min(abs(ta),abs(ta-la))<=2.5;edgeb=min(abs(tb),abs(tb-lb))<=2.5
                family='L' if edgea and edgeb else 'T'
                for dr,dc in ((-1,-1),(-1,1),(1,-1),(1,1),(-1,0),(1,0),(0,-1),(0,1)):
                    # Offset both coordinates at a corner to leave room for
                    # the aircraft as well as the bomb's physical radius.
                    add(intersection+stand*np.array([dr,dc]),family,intersection)
            elif dot>.96:
                normal=np.array([-u[1],u[0]])
                separation=abs(float((c-a)@normal))
                if not 2*stand<=separation<=2*radius_px/resolution:continue
                ca=float((c-a)@u);da=float((d-a)@u)
                lo=max(0.,min(ca,da));hi=min(la,max(ca,da))
                if hi-lo<3:continue
                signed=float((c-a)@normal)
                for along in np.linspace(lo,hi,5):
                    center=a+along*u+.5*signed*normal
                    add(center,'corridor',center)
    # Thick interiors may be unobserved. Detect only an observed 2D wall group,
    # and rank reachable contour-near candidates by measured WALL mass, never
    # fill its interior or assume an unseen box is solid.
    n,labels,stats,_=cv2.connectedComponentsWithStats(wall,connectivity=8)
    rr=int(math.ceil(radius_px/resolution));yy,xx=np.mgrid[-rr:rr+1,-rr:rr+1]
    kernel=((xx*resolution)**2+(yy*resolution)**2<=radius_px**2).astype(np.float32)
    mass=cv2.filter2D(wall.astype(np.float32),-1,kernel,borderType=cv2.BORDER_CONSTANT)
    group=np.zeros_like(wall)
    for label in range(1,n):
        x,y,cw,ch,area=stats[label]
        if cw>=6 and ch>=6 and area>=16:
            group[max(0,y-rr):min(h,y+ch+rr),max(0,x-rr):min(w,x+cw+rr)]=1
    scores=np.where(reachable&(state==1)&(group>0),mass,-1.)
    for _ in range(10):
        r,c=np.unravel_index(int(np.argmax(scores)),scores.shape)
        if scores[r,c]<=0:break
        add((r,c),'group',(r,c));scores[max(0,r-3):r+4,max(0,c-3):c+4]=-1
    return tuple(out.values())


def wall_pixels_in_circle(weights, center_rc, radius_px):
    """Sparse spatial coverage; weights=0 for FREE/UNKNOWN/non-wall entities."""
    weights=np.asarray(weights);h,w=weights.shape;r,c=center_rc
    top=max(0,int(math.floor(r-radius_px)));bottom=min(h,int(math.ceil(r+radius_px))+1)
    left=max(0,int(math.floor(c-radius_px)));right=min(w,int(math.ceil(c+radius_px))+1)
    yy,xx=np.mgrid[top:bottom,left:right]
    use=((yy-r)**2+(xx-c)**2<=radius_px**2)&(weights[top:bottom,left:right]>0)
    return (yy[use]*w+xx[use]).astype(np.int32),weights[top:bottom,left:right][use].astype(float)


def marginal_wall_value(ids, weights, shape, previous_centers, radius_px):
    ids=np.asarray(ids);weights=np.asarray(weights)
    rows,cols=np.divmod(ids,shape[1]);covered=np.zeros(len(ids),bool)
    for r,c in previous_centers:
        covered|=(rows-r)**2+(cols-c)**2<=radius_px**2
    return float(weights[~covered].sum())


def select_portfolio(candidates, count, capacities, gain, min_separation=24.,min_time_gap=60):
    """Offline opportunity portfolio, not a distributed/executable scheduler.

    Gain is recomputed after every selection; per-aircraft inventories and
    settling intervals are hard constraints. min_separation is the official
    physical 24px rule, not an overlap penalty. No map identity is consulted.
    """
    selected=[];stock=dict(capacities);remaining=list(candidates)
    for _ in range(count):
        scored=[]
        for candidate in remaining:
            if stock.get(candidate['drone'],0)<=0:continue
            if any(np.linalg.norm(np.asarray(candidate['pixel'])-a['pixel'])<min_separation for a in selected):continue
            if any(candidate['drone']==a['drone'] and abs(candidate['step']-a['step'])<min_time_gap for a in selected):continue
            value=gain(candidate,selected)
            scored.append((value,-candidate['cost'],-candidate['step'],candidate))
        if not scored:break
        value,_,_,best=max(scored,key=lambda a:a[:3])
        if value<=0:break
        selected.append(best);stock[best['drone']]-=1;remaining=[c for c in remaining if c is not best]
    return selected
