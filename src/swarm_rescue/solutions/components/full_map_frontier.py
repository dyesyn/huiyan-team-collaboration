"""Submission-only full-map residual information. No movement objects or pose inputs.

Every FREE/UNKNOWN frontier cell is included, including singletons. Rays are
optimistic visibility potential from those cells, not collision-safe destinations.
Chunking bounds memory only; no nearest-K or value-K spatial truncation occurs.
"""
import numpy as np
import cv2

def area_weights(shape,width,height,resolution):
    rows,cols=shape
    ww=np.minimum(resolution,np.maximum(0,width-np.arange(cols)*resolution))
    hh=np.minimum(resolution,np.maximum(0,height-np.arange(rows)*resolution))
    return hh[:,None]*ww[None,:]*100./(width*height)

class FullMapFrontier:
    def __init__(self,width,height,resolution,ray_range):
        self.width=width;self.height=height;self.resolution=resolution
        angles=np.arange(16)*2*np.pi/16
        distances=np.arange(0,ray_range/resolution,.5)+.5
        self.dr=np.rint(np.sin(angles)[:,None]*distances).astype(int)
        self.dc=np.rint(np.cos(angles)[:,None]*distances).astype(int)
        self.weights=None

    def extract(self,state):
        if self.weights is None:self.weights=area_weights(state.shape,self.width,self.height,self.resolution)
        unknown=state==0
        adjacent=cv2.dilate(unknown.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))>0
        mask=(state==1)&adjacent;cells=np.argwhere(mask)
        visible=np.zeros(state.size,bool);rows,cols=state.shape
        # All frontier cells, deterministic global order. No pose or path is read.
        for offset in range(0,len(cells),64):
            batch=cells[offset:offset+64]
            rr=batch[:,0,None,None]+self.dr[None,:,:]
            cc=batch[:,1,None,None]+self.dc[None,:,:]
            valid=(rr>=0)&(rr<rows)&(cc>=0)&(cc<cols)
            r=np.clip(rr,0,rows-1);c=np.clip(cc,0,cols-1)
            stop=(~valid)|(state[r,c]==2)|(state[r,c]==3)
            reach=~np.maximum.accumulate(stop,axis=2)
            hit=reach&unknown[r,c]
            visible[(r[hit]*cols+c[hit]).ravel()]=True
        return dict(frontier_cells=int(mask.sum()),frontier_pp=float(self.weights[mask].sum()),
            visible_unknown_cells=int(visible.sum()),visible_unknown_pp=float(self.weights.ravel()[visible].sum()),
            known_pp=float(self.weights[~unknown].sum()),all_frontiers_processed=True,
            physical_reachability='not claimed; optimistic map-only visibility potential')
