"""One continuous velocity/heading executor using the official free recurrence.

Risk projection, braking and recovery belong to this one executor. No MPC,
TeamBehavior command, simulator state, or additional force producer is called.
"""
from collections import Counter,deque
import math
import numpy as np
from swarm_rescue.solutions.components.command_pose import CommandPoseFilter,CommandDynamics,wrap
from swarm_rescue.solutions.experiment_motion import safe_command


class TrackingPoseFilter(CommandPoseFilter):
    """Preserve the F1 scan pipeline; remove LiDAR-triggered velocity variance."""
    def __init__(self):
        super().__init__();self.velocity_measurement=None

    def process_noise(self,near,continuous):
        return (.18 if continuous else .35,1e-4,.002)

    def correct_velocity(self):
        z=self.velocity_measurement
        if z is None or np.shape(z)!=(2,) or not np.isfinite(z).all():return
        H=np.zeros((2,8));H[0,2]=1.;H[1,3]=1.
        residual=np.asarray(z)-self.x[2:4]
        residual*=min(1.,2./max(1e-9,float(np.linalg.norm(residual))))
        R=np.eye(2)*.16;S=H@self.P@H.T+R
        K=np.linalg.solve(S,(self.P@H.T).T).T
        self.x+=K@residual
        A=np.eye(8)-K@H;self.P=A@self.P@A.T+K@R@K.T
        self.P=.5*(self.P+self.P.T)


def route_reference(position,path,lookahead=32.):
    points=np.asarray(path,float)
    if len(points)==0:return None,0.
    if len(points)==1:return points[0],float(np.linalg.norm(points[0]-position))
    a=points[:-1];v=np.diff(points,axis=0);length=np.linalg.norm(v,axis=1)
    t=np.clip(np.sum((position-a)*v,axis=1)/np.maximum(1e-8,length**2),0.,1.)
    projections=a+t[:,None]*v
    i=int(np.argmin(np.sum((projections-position)**2,axis=1)))
    remaining=float((1-t[i])*length[i]+length[i+1:].sum())
    point=projections[i];distance=lookahead
    for target in points[i+1:]:
        d=target-point;n=float(np.linalg.norm(d))
        if n>=distance:return point+d*distance/max(1e-9,n),remaining
        distance-=n;point=target
    return points[-1],remaining


class ContinuousExecutor:
    def __init__(self,identifier,team_size,parameters):
        self.identifier=identifier;self.team_size=team_size;self.p=parameters
        self.last_u=np.zeros(3);self.travel_angle=None;self.waypoint=None
        self.positions=deque(maxlen=100);self.modes=Counter();self.counts=Counter()
        self.last_navigation={};self.progress=deque(maxlen=48);self.key=None
        self.failure=False;self.failure_reason='';self.last={};self.events=[]
        self.recovery_until=0;self.heading_reference=None;self.no_progress=0

    @staticmethod
    def live_hits(obs,angles,sites=()):
        if obs.lidar is None or obs.position is None or obs.heading is None:return np.empty((0,2))
        ranges=np.asarray(obs.lidar);valid=np.isfinite(ranges)&(ranges>=0)&(ranges<298.)
        for obj in obs.semantic or ():
            if obj.entity_type.name=='BOMB' and math.isfinite(obj.distance):
                gap=np.abs((angles-obj.angle+math.pi)%(2*math.pi)-math.pi)
                valid&=~((gap<.15)&(np.abs(ranges-obj.distance)<20.+.05*obj.distance))
        theta=np.asarray(angles)[valid]+obs.heading
        hits=np.asarray(obs.position)+ranges[valid,None]*np.column_stack((np.cos(theta),np.sin(theta)))
        if sites and len(hits):
            keep=np.ones(len(hits),bool)
            for site in sites:keep&=np.linalg.norm(hits-np.asarray(site),axis=1)>=18.
            hits=hits[keep]
        return hits

    def risk_velocity(self,position,velocity,hits,peer_positions=()):
        out=np.asarray(velocity,float).copy()
        obstacles=[]
        if len(hits):obstacles.extend((p,16.) for p in hits)
        obstacles.extend((np.asarray(p),32.) for p in peer_positions)
        # Half-space projection constrains closing speed, not tangential travel.
        for point,radius in sorted(obstacles,key=lambda item:float(np.linalg.norm(item[0]-position)))[:24]:
            delta=np.asarray(point)-position;distance=float(np.linalg.norm(delta))
            if distance<1e-6:continue
            normal=delta/distance
            safe_closing=math.sqrt(2*.45*max(0.,distance-radius))
            closing=float(out@normal)
            if closing>safe_closing:out-=(closing-safe_closing)*normal
        return out

    def command(self,state,path,now,key,*,speed=2.5,hold=False,contact=False,hits=(),peers=(),links=()):
        x=np.asarray(state,float)[:5]
        if not np.isfinite(x).all():raise ValueError('finite measured state required')
        reference,remaining=route_reference(x[:2],path)
        if key!=self.key:
            self.key=key;self.progress.clear();self.failure=False;self.failure_reason=''
        self.progress.append((int(now),x[:2].copy(),remaining))
        stationary=(len(self.progress)>=24 and now-self.progress[0][0]>=23
                    and np.linalg.norm(x[:2]-self.progress[0][1])<4.)
        self.failure=False
        if reference is None:
            self.failure=True;self.failure_reason='missing_reference';hold=True
        elif stationary and not hold and not contact and remaining>24:
            self.failure=True;self.failure_reason='no_motion_progress'
        if self.failure:
            self.counts[self.failure_reason]+=1
        if hold or reference is None or self.failure:
            desired=np.zeros(2);mode='hold' if hold else 'replan'
        else:
            delta=reference-x[:2];norm=float(np.linalg.norm(delta))
            terminal_distance=float(np.linalg.norm(np.asarray(path[-1])-x[:2]))
            target_speed=min(speed,math.sqrt(2*.4*max(0.,terminal_distance-(14. if not contact else 16.))))
            desired=delta/max(1e-9,norm)*target_speed
            # A control-barrier velocity constraint for confirmed tree edges.
            # It changes the one reference velocity, never adds another force.
            for peer_position,peer_velocity in links:
                offset=x[:2]-np.asarray(peer_position);distance=float(np.linalg.norm(offset))
                if distance<1e-6:continue
                normal=offset/distance
                outward=float((desired-np.asarray(peer_velocity))@normal)
                bound=.15*((250.-24.-24.)-distance)
                if outward>bound:desired-=(outward-bound)*normal
            desired*=min(1.,speed/max(1e-9,float(np.linalg.norm(desired))))
            desired=self.risk_velocity(x[:2],desired,np.asarray(hits).reshape(-1,2),peers)
            mode='contact' if contact else 'track'
        if np.linalg.norm(desired)>.15:
            target_angle=math.atan2(desired[1],desired[0])
            if self.heading_reference is None:self.heading_reference=target_angle
            self.heading_reference+=float(np.clip(wrap(target_angle-self.heading_reference),-.08,.08))
        elif self.heading_reference is None:self.heading_reference=float(x[4])
        world=((1-CommandDynamics.D)*desired+.32*(desired-x[2:4]))/CommandDynamics.C
        world/=max(1.,float(np.linalg.norm(world)))
        c,s=math.cos(x[4]),math.sin(x[4])
        local=np.array([c*world[0]+s*world[1],-s*world[0]+c*world[1]])
        error=wrap(self.heading_reference-x[4])
        turn=0. if abs(error)<.05 else float(np.clip(.65*error,-.55,.55))
        # Limit thrust increments in actuator coordinates. Rotation has its
        # own bounded slew; world velocity constraints were applied above.
        previous=np.array([c*self.last_u[0]-s*self.last_u[1],s*self.last_u[0]+c*self.last_u[1]])
        change=world-previous;world=previous+change*min(1.,.18/max(1e-9,float(np.linalg.norm(change))))
        local=np.array([c*world[0]+s*world[1],-s*world[0]+c*world[1]])
        turn=float(np.clip(turn,self.last_u[2]-.08,self.last_u[2]+.08))
        command=safe_command(local,turn)
        self.last_u=np.array([command[k] for k in ('forward','lateral','rotation')])
        self.travel_angle=self.heading_reference;self.modes[mode]+=1;self.counts['outputs']+=1
        self.last=dict(step=int(now),key=key,mode=mode,remaining=remaining,reference=None if reference is None else reference.tolist(),
                       desired_velocity=desired.tolist(),command=command.copy(),failure=self.failure,reason=self.failure_reason)
        self.last_navigation=self.last.copy();return command


def predict_reference(state,path,speed=2.5,horizon=18,executor=None,hits=(),links=()):
    """Pure forecast using the same continuous policy and public recurrence."""
    x=np.asarray(state,float)[:5].copy();result=[x[:2].tolist()]
    pure=ContinuousExecutor(0,1,None)
    if executor is not None:
        pure.last_u=executor.last_u.copy();pure.heading_reference=executor.heading_reference
    for step in range(horizon):
        command=pure.command(x,path,step,'prediction',speed=speed,hits=hits,
                             hold=len(path)==1,
                             links=[(np.asarray(p)+np.asarray(v)*step,v) for p,v in links])
        x,_=CommandDynamics.predict(x,command);result.append(x[:2].tolist())
    return result
