"""Second shooting policy: causal progress, non-teleporting uncertain contacts.

The v1 model/actions stay available in shooting_control.py. No simulator state,
truth geometry, map edits or task selection are used by this module.
"""
from collections import deque
import math
import time
import numpy as np

from swarm_rescue.solutions.components.shooting_control import (
    Dynamics, LocalField as OriginalField, ShootingController as OriginalController,
    ShootingParameters, free_step, project_route,
)

# Convex hull of the public drone_v2.png hitbox with the official sprite flips.
# These are asset coordinates, not a runtime body or a measured world position.
HULL = np.array([[-13.,10.],[-10.,13.],[10.,13.],[12.,11.],
                 [12.,-11.],[5.,-12.],[-11.,-12.],[-13.,-10.]])


def hull_support(normals, headings):
    c,s=np.cos(headings),np.sin(headings)
    # Transform the world normal into the body frame before the support query.
    local=np.column_stack((c*normals[:,0]+s*normals[:,1],
                           -s*normals[:,0]+c*normals[:,1]))
    return np.max(local @ HULL.T,axis=1)


class LocalField(OriginalField):
    def __init__(self,state,grid,ranges,angles,p,waived=None):
        super().__init__(state,grid,ranges,angles,p,waived)
        hit=np.isfinite(ranges)&(ranges>=0)&(ranges<grid.p.lidar_range-1.)
        theta=angles[hit]+state[4]
        self.hits=state[:2]+ranges[hit,None]*np.column_stack((np.cos(theta),np.sin(theta)))
        self.sensor_origin=state[:2].copy()

    def blocked(self,start,target,heading):
        """Persistent centreline obstruction, not a veto on ordinary grazing."""
        d=np.asarray(target)-start;length=float(np.linalg.norm(d))
        if length<12. or len(self.hits)<3:return False
        direction=d/length;rel=self.hits-start
        along=rel @ direction
        cross=np.abs(rel[:,0]*direction[1]-rel[:,1]*direction[0])
        width=float(hull_support(direction[None,:],np.array([heading]))[0])
        return bool(np.count_nonzero((along>3.)&(along<min(length-2.,56.))&(cross<.45*width))>=3)

    def contact_ready(self,state,target):
        delta=np.asarray(target)-state[:2];distance=float(np.linalg.norm(delta))
        if not 1e-6<distance<=32. or not len(self.hits):return False
        direction=delta/distance;rel=self.hits-state[:2];along=rel @ direction
        cross=np.abs(rel[:,0]*direction[1]-rel[:,1]*direction[0])
        width=float(hull_support(direction[None,:],state[4:5])[0])
        return bool(np.count_nonzero((along>0)&(along<=width+3.)&(cross<6.))>=3)


def contact_step(states,actions,field):
    """One free-flight step plus bounded Coulomb/restitution approximation.

    Actual Pymunk uses 10 microsteps, polygon manifolds and angular impulses.
    This aggregate model cannot reproduce those. In particular, it never pushes
    an initially overlapping pose outward and then rewards that correction.
    """
    old=np.asarray(states);x=free_step(old,actions)
    dist,normal=field.sample(x[:,:2]);before,_=field.sample(old[:,:2])
    radius=hull_support(normal,x[:,4])
    gap=dist-radius
    old_gap=before-hull_support(normal,old[:,4])
    touch=gap<1.
    delta=x[:,:2]-old[:,:2]
    inward_move=np.maximum(0.,-np.sum(delta*normal,axis=1))
    # Suppress only the newly produced inward displacement. Existing overlap
    # is uncertainty; no 4px/frame corrective drift is fabricated.
    suppress=np.minimum(inward_move,np.maximum(0.,np.minimum(old_gap,0.)-gap))
    x[:,:2]+=touch[:,None]*suppress[:,None]*normal
    vn=np.sum(x[:,2:4]*normal,axis=1)
    tangent=x[:,2:4]-vn[:,None]*normal
    vt=np.linalg.norm(tangent,axis=1)
    impulse=(1.+.25)*np.maximum(0.,-vn)
    friction=np.minimum(vt,.81*impulse)
    tangent*=np.maximum(0.,1.-friction/np.maximum(1e-8,vt))[:,None]
    bounced=np.where(vn<0.,-.25*vn,vn)
    response=tangent+bounced[:,None]*normal
    x[:,2:4]=np.where(touch[:,None],response,x[:,2:4])
    return x,touch,normal,np.maximum(0.,-gap)


class ShootingController(OriginalController):
    def __init__(self,parameters=ShootingParameters()):
        super().__init__(parameters)
        self.progress_history=deque(maxlen=80)
        self.memory=deque(maxlen=8)
        self.progress_checkpoint=None
        self.last_progress=None
        self.recovery_started=None
        self.recovery_attempts=0
        self.last_health=None
        self.damage_debt=0.
        self.model_error=0.
        self.failure_reason=''

    def observe_progress(self,now,key,remaining,position,*,holding=False,contact=False,health=None):
        """Success needs confirmed path gain; lateral displacement is irrelevant."""
        if key!=self.key:
            self.key=key;self.progress_history.clear()
            self.progress_checkpoint=remaining;self.last_progress=now
            self.recovery_started=None;self.recovery_until=0;self.recovery_attempts=0
            self.failure=False;self.failure_reason=''
        loss=0. if health is None or self.last_health is None else max(0.,self.last_health-health)
        if health is not None:self.last_health=health
        if loss and self.recovery_started is not None:self.damage_debt+=loss
        self.memory=deque((m for m in self.memory if m['until']>now),maxlen=8)
        if holding or contact or remaining is None or not math.isfinite(remaining):return
        self.progress_history.append((now,float(remaining),np.asarray(position).copy()))
        recent=[s[1] for s in list(self.progress_history)[-5:]]
        median=float(np.median(recent))
        if self.progress_checkpoint is None:self.progress_checkpoint=median
        progress=len(recent)>=5 and median<=self.progress_checkpoint-8.
        if progress:
            self.progress_checkpoint=median;self.last_progress=now;self.damage_debt=0.
            if self.recovery_started is not None:
                self.counts['effective_recoveries']+=1
                self.events.append(dict(step=now,event='progress_resumed',key=key,
                    started=self.recovery_started,confirmed_remaining=median))
            self.recovery_started=None;self.recovery_until=0;self.recovery_attempts=0
        stalled=now-self.last_progress>=self.p.stall_window
        if not stalled:return
        self.counts['no_progress_steps']+=1
        if self.recovery_started is None:
            self.recovery_started=now
            self.events.append(dict(step=now,event='stall_started',key=key,position=list(map(float,position))))
        if now>=self.recovery_until:
            if self.recovery_attempts:
                self.counts['failed_recovery_attempts']+=1
                self.events.append(dict(step=now,event='recovery_failed',key=key,attempt=self.recovery_attempts))
            if np.linalg.norm(self.last_force)>.25:
                self.memory.append(dict(until=now+96,force=self.last_force.copy(),position=np.asarray(position).copy()))
            self.recovery_attempts+=1;self.recovery_until=now+self.p.recovery_steps
            self.counts['recoveries']+=1
            self.events.append(dict(step=now,event='recovery',key=key,attempt=self.recovery_attempts,
                position=list(map(float,position)),failed_force=self.last_force.tolist()))
        self.failure=(now-self.recovery_started>=self.p.failure_steps or self.recovery_attempts>3)
        if self.failure:self.failure_reason='controller_no_path_progress'

    def choose(self,state,route,speed,field,now,key,*,holding=False,contact=False,
               remaining=None,record=True,preferred_heading=None,health=None):
        started=time.perf_counter();state=np.asarray(state,float)[:5].copy()
        route=np.asarray(route,float)
        route=route[np.r_[True,np.linalg.norm(np.diff(route,axis=0),axis=1)>1e-5]]
        if len(route)<2:route=np.vstack((state[:2],state[:2]+[1e-4,0.]))
        arc0,dev0,tangent=project_route(state[None,:2],route)
        direction=tangent[0] if preferred_heading is None else np.array([math.cos(preferred_heading),math.sin(preferred_heading)])
        if record:
            if self.last.get('step')==now-1 and 'first_prediction' in self.last:
                error=float(np.linalg.norm(state[2:4]-np.asarray(self.last['first_prediction'])[2:4]))
                self.model_error=.8*self.model_error+.2*min(4.,error)
            self.observe_progress(now,key,remaining,state[:2],holding=holding,contact=contact,health=health)
        recovering=self.recovery_started is not None and not contact and not holding
        seq=self.sequences(state,direction,speed)
        x=np.repeat(state[None,:],len(seq),axis=0)
        scores=np.zeros(len(seq));contacts=np.zeros(len(seq),int);pressure=np.zeros(len(seq));trajectory=[]
        distance,_=field.sample(state[None,:2])
        for h in range(self.p.horizon):
            old=x.copy();x,touch,normal,overlap=contact_step(old,seq[:,h],field)
            c,s=np.cos(old[:,4]),np.sin(old[:,4])
            force=np.column_stack((c*seq[:,h,0]-s*seq[:,h,1],s*seq[:,h,0]+c*seq[:,h,1]))
            inward=np.maximum(0.,-np.sum(force*normal,axis=1))
            contacts+=touch;pressure+=touch*inward
            moved=np.linalg.norm(x[:,:2]-old[:,:2],axis=1)
            scores-=(.1 if contact else .25)*touch
            scores-=(.35 if contact else 2.+self.model_error+self.damage_debt)*touch*inward*np.maximum(0.,1.-moved)
            scores-=.8*np.maximum(0.,np.linalg.norm(x[:,2:4],axis=1)-speed)**2
            # Contact friction/manifolds are uncertain: repeated predicted
            # grazing must not offer a cheap, deterministic slide along a wall.
            if not contact:scores-=.05*contacts*touch*(1.+self.model_error)
            for m in self.memory:
                if np.linalg.norm(state[:2]-m['position'])<48.:
                    similarity=force @ m['force']/max(.25,float(np.linalg.norm(m['force'])))
                    scores-=.6*np.maximum(0.,similarity-.35)*(1.+touch)
            if recovering:
                d,_=field.sample(x[:,:2]);scores+=.12*np.minimum(d,32.)
            if holding:scores-=.4*np.sum((x[:,:2]-route[-1])**2,axis=1)+2.*np.sum(x[:,2:4]**2,axis=1)
            trajectory.append(x.copy())
        trajectory=np.stack(trajectory)
        aa,dd,_=project_route(trajectory[:,:,:2].reshape(-1,2),route)
        aa,dd=aa.reshape(self.p.horizon,-1),dd.reshape(self.p.horizon,-1)
        confidence=1./(1.+.15*contacts*(1.+min(2.,self.model_error)))
        gains=aa-arc0[0]
        positive=np.maximum(gains,0.)*confidence[None,:]+np.minimum(gains,0.)
        scores+=np.sum(.15*positive-(.008 if recovering else .035)*dd**2,axis=0)
        arc,dev,tangent=project_route(x[:,:2],route)
        advance=arc-arc0[0]
        scores+=2.*(np.maximum(advance,0.)*confidence+np.minimum(advance,0.))
        scores+=.4*np.sum(x[:,2:4]*tangent,axis=1)
        # No Euclidean endpoint pull: temporary retreat along a valid detour
        # is handled by the supplied route, not a shortcut through its corner.
        error=(np.arctan2(tangent[:,1],tangent[:,0])-x[:,4]+math.pi)%(2*math.pi)-math.pi
        scores-=.18*error**2
        if self.last:scores-=.12*(seq[:,0,2]-self.last['command'][2])**2
        best=int(np.argmax(scores));action=seq[best,0].copy()
        c,s=math.cos(state[4]),math.sin(state[4])
        self.last_force=np.array([c*action[0]-s*action[1],s*action[0]+c*action[1]])
        self.last=dict(step=int(now),key=key,position=state[:2].tolist(),velocity=state[2:4].tolist(),heading=float(state[4]),
            remaining=remaining,command=action.tolist(),predicted_advance=float(advance[best]),predicted_contacts=int(contacts[best]),
            inward_pressure=float(pressure[best]),clearance=float(distance[0]),recovery=bool(recovering),holding=bool(holding),
            contact=bool(contact),navigation_failure=bool(self.failure),candidate_count=len(seq),
            first_prediction=trajectory[0,best].tolist(),contact_confidence=float(confidence[best]),model_error=float(self.model_error))
        self.counts['selections']+=1
        if record:
            self.samples.append(self.last.copy())
            if self.counts['no_progress_steps'] and recovering and distance[0]<23.:self.counts['contact_no_progress_steps']+=1
        self.timings.append(time.perf_counter()-started)
        return dict(forward=float(action[0]),lateral=float(action[1]),rotation=float(action[2]),grasper=0,place_bomb=0)
