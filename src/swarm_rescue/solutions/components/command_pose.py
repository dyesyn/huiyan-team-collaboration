"""Command-driven pose estimation; no odometer or measured-velocity input.

Motor forces, damping and the ten engine substeps determine free motion.
Unknown contact impulses do not: they remain process uncertainty, informed
only by current public LiDAR proximity. GPS/compass AR(1) errors are states,
not independent measurements. Fixed-lag smoothing corrects ALL buffered scan
poses before publication; old committed poses are a bounded approximation.
Units are engine steps, not GUI seconds (one step has ten 0.1 substeps).
"""
from collections import deque
import math
import numpy as np


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


class CommandDynamics:
    """Exact free-flight recurrence for the currently documented engine.

    Force is applied once before the first microstep, then Pymunk clears it.
    Position integration precedes velocity integration in each microstep.
    No collision geometry, entity state or simulator body is read here.
    """
    MASS = 50.
    FORCE = 300.
    ANGULAR = .18
    DAMPING = .95
    SUBSTEPS = 10
    H = 1. / SUBSTEPS
    Q = DAMPING ** H
    A = H * float(np.sum(Q ** np.arange(SUBSTEPS)))
    B = FORCE / MASS * H**2 * float(np.sum(Q ** np.arange(SUBSTEPS-1)))
    C = FORCE / MASS * H * Q**(SUBSTEPS-1)
    D = DAMPING
    TURN = ANGULAR * A

    @classmethod
    def predict(cls, state, command):
        """State [x,y,vx,vy,heading,...]; previous executed command only."""
        x = np.asarray(state, float).copy()
        F = np.eye(len(x))
        u = np.clip([command.get('forward', 0.), command.get('lateral', 0.)], -1., 1.)
        u /= max(1., float(np.linalg.norm(u)))
        c, s = math.cos(x[4]), math.sin(x[4])
        force = np.array([c*u[0]-s*u[1], s*u[0]+c*u[1]])
        tangent = np.array([-force[1], force[0]])
        x[:2] += cls.A*x[2:4] + cls.B*force
        x[2:4] = cls.D*x[2:4] + cls.C*force
        x[4] += cls.TURN * float(np.clip(command.get('rotation', 0.), -1., 1.))
        F[:2, 2:4] = np.eye(2)*cls.A
        F[2:4, 2:4] = np.eye(2)*cls.D
        F[:2, 4] = cls.B*tangent
        F[2:4, 4] = cls.C*tangent
        return x, F


class CommandPoseFilter:
    LAG = 96
    PERIOD = 12
    PHI = .98
    BIAS_VAR = np.array([25., 25., math.radians(4.)**2])

    def __init__(self, lag=LAG):
        self.lag = int(lag)
        self.x = self.P = self.last_step = None
        self.history = deque()
        self.latest = {}
        self.counts = dict(updates=0, contact_uncertain=0, outlier=0)

    def process_noise(self, near, continuous):
        """Legacy policy; the independent tracking observer overrides this seam."""
        return (1.5 if near or not continuous else .025,
                .01 if near else 1e-6, .025 if near else .0003)

    def correct_velocity(self):
        """Optional lawful velocity measurement; legacy mapping is unchanged."""
        pass

    def step(self, now, gps, heading, previous_command=None, lidar=None):
        """Causal estimates using only commands issued before this scan."""
        now = int(now)
        if self.last_step == now:
            return ()
        vg = gps is not None and np.shape(gps) == (2,) and np.isfinite(gps).all()
        vh = heading is not None and math.isfinite(float(heading))
        if self.x is None:
            if not vg or not vh:
                return ()
            self.x = np.array([*gps, 0., 0., heading, 0., 0., 0.], float)
            self.P = np.diag([25.,25.,.01,.01,self.BIAS_VAR[2],*self.BIAS_VAR])
            for i, j in zip([0,1,4], [5,6,7]):
                self.P[i,j] = self.P[j,i] = -self.P[i,i]
                self.P[i,i] += 1e-6
            pred, pp, F = self.x.copy(), self.P.copy(), np.eye(8)
        else:
            dt = now-self.last_step
            continuous = dt == 1 and previous_command is not None
            if continuous:
                self.x, F = CommandDynamics.predict(self.x, previous_command)
            else:
                F = np.eye(8)
                self.x[:2] += max(1,dt)*self.x[2:4]
                F[:2,2:4] = np.eye(2)*max(1,dt)
            finite = np.asarray(lidar, float) if lidar is not None else np.array([])
            finite = finite[np.isfinite(finite)]
            # Current scan indicates possible contact during the past step;
            # this is not a collision oracle or an assertion about wall type.
            near = not len(finite) or float(finite.min()) < 32.
            self.counts['contact_uncertain'] += int(near)
            sigma, position_noise, angle_noise = self.process_noise(near, continuous)
            Q = np.zeros((8,8))
            G = np.zeros((8,2));G[:2,:] = np.eye(2)*.5;G[2:4,:] = np.eye(2)
            Q += (sigma**2*max(1,dt))*(G @ G.T)
            Q[:2,:2] += np.eye(2)*position_noise
            Q[4,4] = angle_noise**2*max(1,dt)
            phi = self.PHI**max(1,dt)
            F[5:,5:] = np.eye(3)*phi
            self.x[5:] *= phi
            Q[5:,5:] = np.diag(self.BIAS_VAR)*(1-phi**2)
            self.P = F @ self.P @ F.T + Q
            pred, pp = self.x.copy(), self.P.copy()
            for idx, bias, z in [(0,5,None if not vg else gps[0]),
                                 (1,6,None if not vg else gps[1]),
                                 (4,7,None if not vh else heading)]:
                if z is None:
                    continue
                H = np.zeros(8);H[idx] = H[bias] = 1.
                residual = float(z-H @ self.x)
                if idx == 4:
                    residual = wrap(residual)
                variance = float(H @ self.P @ H)+1e-6
                normal = abs(residual)/math.sqrt(max(1e-12,variance))
                self.counts['outlier'] += int(normal>5.)
                R = 1e-6 + max(0., (normal/5.)**2-1)*variance
                K = self.P @ H/(float(H @ self.P @ H)+R)
                self.x += K*residual
                A = np.eye(8)-np.outer(K,H)
                self.P = A @ self.P @ A.T + R*np.outer(K,K)
                self.P = .5*(self.P+self.P.T)
        self.correct_velocity()
        self.last_step = now
        self.history.append(dict(step=now,filtered=self.x.copy(),cov=self.P.copy(),
                                 predicted=pred,pred_cov=pp,F=F))
        self.counts['updates'] += 1
        return self.smooth(now) if now % self.PERIOD == 0 else ()

    def smooth(self, now, flush=False):
        if not self.history:
            return ()
        rows = list(self.history)
        xs = [q['filtered'].copy() for q in rows]
        ps = [q['cov'].copy() for q in rows]
        for k in range(len(rows)-2,-1,-1):
            b = rows[k+1]
            cross = rows[k]['cov'] @ b['F'].T
            J = np.linalg.solve(b['pred_cov']+np.eye(8)*1e-10,cross.T).T
            delta = xs[k+1]-b['predicted'];delta[4] = wrap(delta[4])
            xs[k] = rows[k]['filtered'] + J @ delta
            ps[k] = rows[k]['cov'] + J @ (ps[k+1]-b['pred_cov']) @ J.T
            ps[k] = .5*(ps[k]+ps[k].T)
        ix = [0,1,4]
        self.latest = {q['step']:(x[ix].copy(),p[np.ix_(ix,ix)].copy())
                       for q,x,p in zip(rows,xs,ps)}
        cutoff = now if flush else now-self.lag
        out = []
        while self.history and self.history[0]['step'] <= cutoff:
            q = self.history.popleft();pose,cov = self.latest[q['step']]
            out.append((q['step'],pose,cov))
        return tuple(out)
