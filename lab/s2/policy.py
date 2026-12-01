"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on incoming work rate and queued backlog, accounting for cold-starting workers."""
    prev_w = mem.get("prev_w", obs.waiting)
    prev_t = mem.get("prev_t", obs.t)
    dt = max(1.0, obs.t - prev_t)
    mem["prev_w"] = obs.waiting
    mem["prev_t"] = obs.t

    # Estimate instantaneous arrival rate (tasks/s): served now + queue growth rate.
    inst_rate = obs.running + max(0.0, (obs.waiting - prev_w) / dt)
    prev_rate = mem.get("rate", inst_rate)
    # Fast attack on rising load, smoother decay on falling load.
    rate = max(inst_rate, 0.5 * inst_rate + 0.5 * prev_rate) if obs.t > 0 else inst_rate
    if inst_rate < prev_rate:
        rate = 0.4 * inst_rate + 0.6 * prev_rate
    mem["rate"] = rate

    target_util = 0.80
    # Amortize draining current backlog over a horizon proportional to decision interval / cold start.
    drain_s = max(float(DECIDE_EVERY), min(20.0, 0.5 * obs.cold_s)) if obs.cold_s > DECIDE_EVERY else float(DECIDE_EVERY)
    needed_rate = rate / target_util + (obs.waiting / drain_s if obs.waiting > 0 else 0.0)
    desired = max(MIN_WORKERS, math.ceil(needed_rate / max(1e-6, obs.capacity)))

    current = obs.ready + obs.starting
    # Never kill cold-starting workers while there is still a backlog waiting.
    if obs.starting > 0 and obs.waiting > 0:
        desired = max(desired, current)

    # Stabilization window before scaling down to avoid thrashing and paying T_cold again.
    window = max(25.0, obs.cold_s)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
