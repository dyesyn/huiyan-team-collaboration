"""Meaningful sensor/fusion contracts, no GUI or true simulator state."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys,math,json
import numpy as np
from swarm_rescue.solutions.experiment_parameters import Parameters
from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.components.measurement_pose import OdometryPoseFilter
from swarm_rescue.solutions.components.measurement_mapping import PoseKeep as PosePreserve

def main():
    checks=[]
    def passed(name):checks.append(name)
    # Strong local wall support cannot become new evidence merely because a
    # different sender broadcasts its classification. Explicit semantics still
    # replace obsolete local evidence.
    a=PosePreserve((128,128),Parameters());a.identifier=0;c=55
    for t in [3,15,27,39]:a.accumulate([c],[2],np.array([0.,0.]),0.,t,0)
    prior=float(a.log_odds.ravel()[c]);assert prior>3
    b=ProbabilityMapping((128,128),Parameters());b._apply(np.array([c]),np.array([1]),np.array([40]),np.array([1]),40)
    records=tuple(b.tile(i) for i in range(b.tile_rows*b.tile_cols));a.merge(records,40)
    assert a.log_odds.ravel()[c]==prior
    state=[getattr(a,k).copy() for k in ('state','stamp','source','semantic_stamp','log_odds')];known=a.known_count
    a.merge(records,41);a.merge(records,42)
    for k,v in zip(('state','stamp','source','semantic_stamp','log_odds'),state):np.testing.assert_array_equal(getattr(a,k),v)
    assert a.known_count==known;passed('peer classifications preserve independent local evidence; repeat delivery idempotent')
    b.classify([c],3,43,1);a.merge(tuple(b.tile(i) for i in range(b.tile_rows*b.tile_cols)),43)
    assert a.state.ravel()[c]==3 and a.log_odds.ravel()[c]==0;passed('fresh non-wall semantics revoke obsolete evidence')
    a._apply(np.array([c]),np.array([2]),np.array([70]),np.array([2]),70)
    assert a.state.ravel()[c]==3;passed('new ordinary peer ray cannot erase explicit non-wall semantics')
    # Native relay preserves observation clocks and origins (not receive time).
    relay=PosePreserve((128,128),Parameters());relay.identifier=2
    relay.merge(tuple(a.tile(i) for i in range(a.tile_rows*a.tile_cols)),80)
    assert relay.stamp.ravel()[c]==43 and relay.source.ravel()[c]==1;passed('relay retains source and observation timestamp')
    # Same-time WALL wins irrespective of packet arrival order.
    for order in [(1,2),(2,1)]:
        g=PosePreserve((128,128),Parameters())
        for value in order:g._apply(np.array([c]),np.array([value]),np.array([50]),np.array([value]),50)
        assert g.state.ravel()[c]==2
    passed('fusion tie ordering deterministic')
    # Validate previous/current frame correction under a 0.5rad turn. The
    # synthetic body velocity observation must have near-zero residual.
    f=OdometryPoseFilter();f.x=np.array([0.,0.,2.,0.,.5,0.,0.,0.]);f.P=np.eye(8)*.1
    f.odometry=np.array([2.,0.,.5]);before=f.x.copy();f.correct_velocity()
    np.testing.assert_allclose(f.x,before,atol=1e-12);passed('odometer alpha-theta frame conversion during turns')
    f.odometry=np.array([np.nan,0.,0.]);before=f.x.copy();f.correct_velocity();np.testing.assert_array_equal(f.x,before)
    passed('invalid odometry cannot poison state')
    # Bias errors must remain AR states; stationary correlated noisy compass
    # readings must not be treated as independent absolute poses.
    f=OdometryPoseFilter();rng=np.random.default_rng(17);bias=0.;raw=[];filtered=[]
    for t in range(2,302):
        bias=.98*bias+rng.normal(0,math.radians(4)*math.sqrt(1-.98**2))
        f.odometry=np.zeros(3);f.step(t,np.zeros(2),bias,dict(forward=0,lateral=0,rotation=0))
        assert np.isfinite(f.x).all() and np.linalg.eigvalsh(f.P).min()>-1e-8
        if t>80:raw.append(bias);filtered.append(f.x[4])
    assert np.sqrt(np.mean(np.square(filtered)))<np.sqrt(np.mean(np.square(raw)))
    passed('AR bias model, finite symmetric positive covariance and stationary heading improvement')
    print(json.dumps(dict(passed=True,count=len(checks)),ensure_ascii=False))
if __name__=='__main__':main()
