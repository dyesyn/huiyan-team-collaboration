"""Per-agent navigation ownership. No simulator, map or radio dependencies."""
from collections import Counter, deque
from dataclasses import dataclass, field
import math


TERMINAL = frozenset(('succeeded', 'failed', 'expired', 'cancelled'))
KINDS = frozenset(('frontier', 'handoff', 'placement'))


@dataclass(frozen=True)
class NavigationTask:
    key: str
    source: str
    kind: str
    target: tuple
    benefit: float
    cost: float
    created: int
    valid_until: int
    deadline: int
    interruptible: bool = True
    radius: float = 18.
    speed_limit: float = 2.5
    not_before: int = 0
    min_hold: int = 36
    max_active: int = 300
    success_event: str = 'arrived'
    failure_conditions: tuple = ('unreachable', 'no_progress')

    def __post_init__(self):
        if (not isinstance(self.key,str) or not self.key or not isinstance(self.source,str)
                or not self.source or self.kind not in KINDS):
            raise ValueError('task needs a stable key, source and supported kind')
        if (len(self.target) != 2 or not all(math.isfinite(float(v)) for v in self.target)
                or not all(math.isfinite(v) and v >= 0 for v in (self.benefit, self.cost, self.radius, self.speed_limit))):
            raise ValueError('finite 2-D target and nonnegative benefit/cost/constraints required')
        if (not all(math.isfinite(v) for v in (self.created,self.valid_until,self.deadline,self.not_before,
                                               self.min_hold,self.max_active))
                or self.created < 0 or self.valid_until <= self.created or self.deadline <= self.created
                or self.max_active <= 0 or self.min_hold < 0 or self.min_hold > self.max_active):
            raise ValueError('task requires bounded validity, deadline and active lifetime')
        # Snapshots, not a mutable producer-owned target or condition list.
        object.__setattr__(self, 'target', tuple(map(float, self.target)))
        object.__setattr__(self, 'failure_conditions', tuple(self.failure_conditions))


@dataclass
class TaskRecord:
    task: NavigationTask
    status: str = 'proposed'
    reason: str = ''
    activated: int = -1
    active_steps: int = 0
    progress_at: int = -1
    best_remaining: float = math.inf


class MissionManager:
    """Only the selected task may own navigation; safety always runs outside.

    Placement ages into service; bounded noninterruptible tasks remain bounded.
    A refreshed offer cannot reset its original age, deadline or active budget.
    Producers report semantic completion; arrival alone does not mean bomb use.
    """
    def __init__(self, hold_margin=12., progress_timeout=150):
        self.records = {}
        self.active_key = None
        self.hold_margin = hold_margin
        self.progress_timeout = progress_timeout
        self.last_tick = None
        self.counts = Counter()
        self.events = deque(maxlen=160)

    @property
    def active(self):
        return self.records.get(self.active_key)

    def offer(self, task, now):
        if task.created > now:
            raise ValueError('task creation cannot be in the future')
        existing = self.records.get(task.key)
        if existing is not None:
            old = existing.task
            if (old.source, old.kind, old.target) != (task.source, task.kind, task.target):
                raise ValueError('changed source/type/geometry requires a new task revision key')
            if existing.status not in TERMINAL:
                from dataclasses import replace
                existing.task = replace(task, created=old.created, deadline=min(old.deadline, task.deadline),
                                        max_active=min(old.max_active, task.max_active))
            return existing
        if len(self.records) >= 128:
            obsolete = [k for k,r in self.records.items() if r.status in TERMINAL]
            for key in obsolete[:64]:
                del self.records[key]
            if len(self.records) >= 128:
                raise ValueError('too many live tasks; producer must cancel obsolete revisions')
        record = self.records[task.key] = TaskRecord(task)
        self.counts['offered_'+task.kind] += 1
        return record

    def finish(self, key, now, status, reason):
        if status not in TERMINAL:
            raise ValueError('finish expects a terminal status')
        record = self.records.get(key)
        if record is None or record.status in TERMINAL:
            return
        if self.active_key==key and self.last_tick is not None and now>self.last_tick:
            record.active_steps+=now-self.last_tick
            self.last_tick=now
        record.status, record.reason = status, reason
        self.counts[status+'_'+record.task.kind] += 1
        self.events.append(dict(step=now, key=key, kind=record.task.kind, status=status, reason=reason,
                                active_steps=record.active_steps))
        if self.active_key == key:
            self.active_key = None

    def cancel(self, key, now, reason='producer_cancelled'):
        self.finish(key, now, 'cancelled', reason)

    def score(self, record, now):
        task = record.task
        base = {'frontier':20., 'handoff':52., 'placement':48.}[task.kind]
        value = min(24., 24*task.benefit/max(80.,task.cost))
        age = min(80., max(0, now-task.created)/4) if task.kind == 'placement' else 0.
        urgency = min(60., max(0, 90-(task.deadline-now))) if task.kind == 'placement' else 0.
        return base + value + age + urgency

    def tick(self, now):
        if self.last_tick is not None and now < self.last_tick:
            raise ValueError('mission clock must not move backwards')
        delta = 0 if self.last_tick is None else now-self.last_tick
        if self.active is not None:
            self.active.active_steps += delta
        self.last_tick = now
        for key,record in list(self.records.items()):
            if record.status in TERMINAL:
                continue
            task=record.task
            if now >= min(task.valid_until, task.deadline):
                self.finish(key, now, 'expired', 'validity_or_deadline')
            elif record.active_steps >= task.max_active:
                self.finish(key, now, 'failed', 'active_budget')
        options=[r for r in self.records.values() if r.status not in TERMINAL and now >= r.task.not_before]
        if not options:
            return None
        best=max(options, key=lambda r:(self.score(r,now),-r.task.created,r.task.key))
        current=self.active
        if current is not None and best is not current:
            if (not current.task.interruptible or now-current.activated < current.task.min_hold
                    or self.score(best,now) <= self.score(current,now)+self.hold_margin):
                best=current
        if current is not best:
            if current is not None:
                current.status='paused'
                self.counts['preemptions'] += 1
            best.status='active'
            best.activated=now
            best.progress_at=now
            best.best_remaining=math.inf
            self.active_key=best.task.key
            self.counts['activations_'+best.task.kind] += 1
            self.counts['switches'] += 1
            self.events.append(dict(step=now,key=best.task.key,kind=best.task.kind,status='active'))
        return best.task

    def progress(self, key, now, remaining=None, safety=False):
        record=self.active
        if record is None or record.task.key != key:
            return
        if safety:
            record.progress_at=now
            self.counts['safety_suspensions'] += 1
        elif remaining is not None and math.isfinite(remaining):
            if remaining <= record.best_remaining-16:
                record.best_remaining=remaining
                record.progress_at=now
            elif now-record.progress_at >= self.progress_timeout and 'no_progress' in record.task.failure_conditions:
                self.finish(key,now,'failed','no_progress')

    def diagnostics(self):
        return dict(active=self.active_key,counters=dict(self.counts),events=list(self.events),
                    live=[dict(key=r.task.key,source=r.task.source,kind=r.task.kind,status=r.status,
                               target=r.task.target,deadline=r.task.deadline,active_steps=r.active_steps)
                          for r in self.records.values() if r.status not in TERMINAL])
