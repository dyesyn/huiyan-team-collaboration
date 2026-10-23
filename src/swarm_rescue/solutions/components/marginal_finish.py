"""Periodic legal-information benefit/cost decisions, no Known eligibility.

Score-unit proxies are deliberately NOT official Credit predictions. Novel
surface patches count once, not refreshed timestamps or deep solid UNKNOWN.
Only received peer states enter candidate selection and resource forecasts.
"""
from collections import deque
import math
import cv2
import numpy as np
from swarm_rescue.solutions.components.temporary_exploration import TemporaryExploration


def time_score(step, limit):
    if not limit or limit <= 0:
        return 100.
    return float(np.clip(200.*(1.-step/limit),0.,100.))


class MarginalFinish:
    def __init__(self,grid,parameters):
        self.window = int(np.clip(12*round(math.sqrt(grid.width*grid.height)/16./12.),72,144))
        self.period = max(24,self.window//2)
        self.next_check = 0
        self.history = deque(maxlen=256)
        self.seen_surface = np.zeros(((grid.rows+3)//4,(grid.cols+3)//4),bool)
        self.previous_surface = None
        self.wall_total = 0
        self.quiet = 0
        self.ready = False
        self.attempted = False
        self.checks = []
        self.preview = TemporaryExploration()
        self.last = {}

    def _surface(self,state):
        free = (state==1).astype(np.uint8)
        surface = (state==2)&cv2.dilate(free,np.ones((3,3),np.uint8)).astype(bool)
        padded = np.pad(surface,((0,(-state.shape[0])%4),(0,(-state.shape[1])%4)))
        return padded.reshape(self.seen_surface.shape[0],4,self.seen_surface.shape[1],4).any(axis=(1,3))

    def decide(self,drone,now,hard):
        grid = drone.grid
        if now%12 == 0 or not self.history:
            surface = self._surface(grid.state)
            if self.previous_surface is not None:
                stable = surface & self.previous_surface
                self.wall_total += int(np.count_nonzero(stable & ~self.seen_surface))
                self.seen_surface |= stable
            self.previous_surface = surface
            self.history.append((now,grid.known_count,self.wall_total,grid.remote_new))
        if now>=self.next_check and len(self.history)>1:
            self.next_check = now+self.period
            past = [r for r in self.history if r[0]<=now-self.window]
            old = past[-1] if past else self.history[0]
            dt = max(1,now-old[0])
            H = min(self.window,max(1,(drone._misc_data.max_timestep_limit or now+self.window)-now-12))
            # Keep new FREE/received space as a weaker auxiliary proxy; it is
            # not Credit. Surface evidence and confirmation are independent
            # features but not independent measurements of the same scan.
            new_known = max(0,grid.known_count-old[1])
            new_wall = max(0,self.wall_total-old[2])
            view = (grid.exploration_view(now) if hasattr(grid,'exploration_view')
                    else self.preview.refresh(grid,now))
            pending_surface = int(np.count_nonzero(self._surface(view.state)&~self.seen_surface))
            pending_free = int(np.count_nonzero((view.state==1)&(grid.state==0)))
            # Unique pending union is a one-horizon allowance, never evidence
            # fed back into confirmed odds or multiplied by number of scans.
            map_gain = 50.*(new_wall/self.seen_surface.size+.25*new_known/grid.cell_count)*H/dt
            buffer_gain = 50.*(.5*pending_surface/self.seen_surface.size+.125*pending_free/grid.cell_count)
            frontier = getattr(drone.planner,'status','unknown')
            active = drone.missions.active
            busy = bool(active is not None and active.status=='active' and active.task.kind=='placement')
            gain = 0.
            task_eta = 0.
            obs = getattr(drone,'_finish_observation',None)
            events = tuple(drone.radio.bombs.values())
            scale = max(128.,drone.wall_value.scale)
            if busy and obs is not None:
                gain = drone.wall_value.final(grid,obs,events,now,active.task.target)['remaining']
                distance = math.dist(obs.position,active.task.target) if obs.position is not None else 100.
                task_eta = min(160.,distance/1.5+16.)
            elif obs is not None and drone.carried_bombs_count()>0:
                gain = drone.wall_value.final(grid,obs,events,now)['remaining']
                task_eta = 16.
            intents = drone.intents.active(now)
            # Compare only genuine residual wall gain of received intents.
            intent_gain = 0.
            if obs is not None:
                for intent in intents:
                    if intent[0] != int(drone.identifier):
                        intent_gain = max(intent_gain,drone.wall_value.final(grid,obs,events,now,intent[4])['confirmed_remaining'])
            reference = 10.*max(2.*scale,float(drone.opportunity.last.get('historical',0.)))
            bomb_gain = 20.*max(0.,gain,intent_gain)/reference
            stock = drone.carried_bombs_count()
            # Unspecified future inventory has value only with recent new
            # opportunities. It is not an unconditional ten-bomb barrier.
            future = min(.5,new_wall/max(1.,self.seen_surface.size*.02))
            bomb_gain += min(2,stock)*future*.5
            fresh_peers = [r for r in drone.radio.peers.values() if r[5]]
            # Known counts are monotone. Old received counts remain valid
            # lower bounds; expiring them caused isolated poor-map submission.
            best_known = max([grid.known_count]+[r[4] for r in fresh_peers])
            candidate = grid.known_count>=best_known
            # Incoming incomplete event value uses only currently received
            # advertised counts. Outgoing unacked data cannot improve OUR map.
            comm_gain = 50.*max(0,best_known-grid.known_count)/grid.cell_count
            cost = .1*(time_score(now,drone._misc_data.max_timestep_limit)-time_score(now+H,drone._misc_data.max_timestep_limit))
            expected = map_gain+buffer_gain+bomb_gain+comm_gain
            low = dt>=self.window and expected<=cost+1e-9
            self.quiet = self.quiet+1 if low and candidate else 0
            self.ready = self.quiet>=2
            self.last = dict(step=now,horizon=H,window=self.window,new_known=new_known,new_surface_patches=new_wall,
                map_gain=map_gain,buffer_gain=buffer_gain,bomb_gain=bomb_gain,communication_gain=comm_gain,
                expected=expected,time_cost=cost,net=expected-cost,quiet=self.quiet,ready=self.ready,
                candidate=candidate,known_ratio=grid.known_count/grid.cell_count,peer_best_known=best_known,
                pending=len(grid.pose_pending),pending_surface=pending_surface,pending_free=pending_free,
                task_busy=busy,task_gain=gain,task_eta=task_eta,intents=len(intents),stock=stock,frontier=frontier)
            self.checks.append(self.last.copy())
        slot = (now//2)%drone._team_size==int(drone.identifier)
        pending_pulse = drone.pending_pulse is not None
        reason = None
        if not self.attempted and slot:
            if hard:
                reason = 'ordered actual deadline fallback'
            elif self.ready and not pending_pulse:
                # Revalidate only candidate identity, inventory pulse and
                # newly-created valuable placement/intents between checks.
                peers = [r for r in drone.radio.peers.values() if r[5]]
                candidate = all(grid.known_count>=r[4] for r in peers)
                active = drone.missions.active
                placement = active is not None and active.status=='active' and active.task.kind=='placement'
                if candidate and not placement and not drone.intents.active(now):
                    reason = 'marginal task benefit below time cost'
        if reason:
            self.attempted = True
        return reason
