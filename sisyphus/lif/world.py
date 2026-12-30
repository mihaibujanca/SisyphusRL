"""One private Heavy scene per site. The only inter-scene channel is impulse delivery."""

from dataclasses import dataclass, asdict, field
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ..evaluate_falls import landing, snapshot, restore
from ..motor import Motor
from ..push import observation
from .network import Network, edges

DT = 0.02
STRIDE = 5
INTERVAL = DT * STRIDE
SENSORS = 37
ACTIONS = 5
MAX_OFFSET = 0.045


def ticks(seconds):
    if not np.isfinite(seconds) or seconds < 0 or abs(seconds / DT - round(seconds / DT)) > 1e-7:
        raise ValueError("Use non-negative multiples of 20 ms")
    return round(seconds / DT)


@dataclass
class Source:
    mode: str = "periodic"
    period: float = 4.0
    amplitude: float = 12.0
    omit: float = 0.0
    jitter: float = 0.1
    due: int = 0
    phase: float = 0.0

    def start(self, rng, tick):
        if self.mode not in ("random", "periodic", "quasi", "noisy"):
            raise ValueError(self.mode)
        if not (
            self.period >= DT
            and 0 <= self.omit <= 1
            and self.jitter >= 0
            and np.isfinite(self.amplitude)
        ):
            raise ValueError("Invalid disturbance parameters")
        self.phase = rng.uniform(0, 2 * np.pi)
        self.due = tick + int(rng.uniform(0, self.period / DT))

    def sample(self, rng, tick):
        if tick != self.due:
            return 0.0, False
        gap = self.period
        if self.mode == "random":
            gap = rng.exponential(gap)
        elif self.mode == "quasi":
            gap *= 1 + 0.3 * np.sin(self.phase)
            self.phase += np.pi * (np.sqrt(5) - 1)
        elif self.mode == "noisy":
            gap *= rng.normal(1, self.jitter)
        self.due += max(1, round(gap / DT))
        omitted = rng.random() < self.omit
        return (0.0 if omitted else self.amplitude), omitted


@dataclass
class Site:
    seed: int
    mass: float
    slope: float
    warmup: int
    silent: bool = False
    frozen: bool = False
    terminal: str = ""
    trough: float = 0.0
    sensed: float = 0.0
    memory: list = field(default_factory=list)
    primer: list = field(default_factory=list)
    source: Source | None = None
    climbs: int = 0
    attempt_start: float = 0.0
    peak: float = 0.0
    peak_time: float = 0.0
    steep_time: float | None = None
    landed_at: float | None = None

    def build(self, pool, threads):
        self.motor = Motor(pool, threads, seed=self.seed, mass=self.mass, slope=self.slope)
        self.rng = np.random.default_rng([self.seed, 271])
        self.exploration = np.random.default_rng([self.seed, 613])
        self.peak = self.motor.observe().stone_x

    @property
    def cycle(self):
        return self.motor._cycle

    @property
    def body(self):
        return self.cycle.body

    def sense(self):
        """Translation-invariant Classic features, local stone location and recent shake."""
        d = self.body.data
        p = self.cycle.attempt.actor.policy
        raw = observation(np.r_[0.0, d.qpos, d.qvel], d.sensordata)
        return np.r_[
            np.tanh((raw - p.center) * p.scale), d.qpos[13] / 6.0, np.tanh(self.sensed / 12.0)
        ].astype(np.float32)

    def capacity(self, scale):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Strength multiplier must be positive")
        self.body.model.actuator_forcerange[:] = self.cycle.attempt.capacity * scale

    def tracking(self):
        d = self.body.data
        self.trough = min(self.trough, float(d.qvel[13]))
        if d.qpos[13] > self.peak:
            self.peak = float(d.qpos[13])
            self.peak_time = d.time
        if d.qpos[13] >= 4.21 and self.steep_time is None:
            self.steep_time = d.time - self.attempt_start

    def advance(self, offset, impulse, *, stop_at_landing=False):
        """A landing yields at the start of this tick. Plan before applying any new force."""
        c, d = self.cycle, self.body.data

        def integrate():
            # A brief downhill load on the pelvis and stone, in slope coordinates.
            d.qfrc_applied[[0, 13]] = np.array([-0.7, -0.3]) * impulse / DT
            try:
                return self.motor.tick(offset if c.phase == "push" else None)
            finally:
                d.qfrc_applied[[0, 13]] = 0.0

        outcome = integrate()
        event = {}
        if outcome == "landed":
            self.landed_at = d.time
            shed = self.mass * max(0.0, min(0.0, float(d.qvel[13])) - self.trough)
            event.update(
                kind="landing",
                impulse=shed,
                side=landing(self.body)["side"],
                trigger=c.trigger,
                attempt=self.climbs,
                peak_m=self.peak,
                ascent_s=self.peak_time - self.attempt_start,
                steep_s=self.steep_time,
                failure_s=d.time - self.attempt_start,
            )
            if stop_at_landing:
                return event
            start = perf_counter()
            planned = self.motor.begin_recovery("classic")
            event.update(planned=planned, planning_s=perf_counter() - start)
            if not planned:
                self.terminal = "no_plan"
                return event
            outcome = integrate()
        if outcome == "handoff":
            event.update(kind="handoff", recovery_s=d.time - self.landed_at, attempt=self.climbs)
            self.climbs += 1
            self.attempt_start = self.peak_time = d.time
            self.peak = float(d.qpos[13])
            self.steep_time = None
            self.trough = 0.0
        elif outcome == "summit":
            self.terminal = "summit"
            event.update(kind="summit")
        if c.phase != "rise":
            self.tracking()
        return event

    def state(self):
        c = self.cycle
        # The evaluator already captures mjSTATE_INTEGRATION, grip, solver warm
        # start, gait, loads and search RNG. Also retain a partially executed rise.
        return dict(
            site=asdict(self),
            base=snapshot(c),
            phase=c.phase,
            quiet=c.quiet,
            plan=c.plan if c.phase == "rise" else None,
            index=getattr(c, "index", 0),
            capacity=self.body.model.actuator_forcerange.copy(),
            rng=self.rng.bit_generator.state,
            exploration=self.exploration.bit_generator.state,
            sensors=self.body.data.sensordata.copy(),
        )

    @classmethod
    def load(cls, record, pool, threads):
        fields = record["site"].copy()
        # Branches can share a snapshot, but each must own its history.
        fields["memory"] = list(fields["memory"])
        fields["primer"] = list(fields["primer"])
        if fields["source"]:
            fields["source"] = Source(**fields["source"])
        site = cls(**fields)
        peak = site.peak
        site.build(pool, threads)
        site.peak = peak
        site.rng.bit_generator.state = record["rng"]
        if "exploration" in record:
            site.exploration.bit_generator.state = record["exploration"]
        c = site.cycle
        site.body.model.actuator_forcerange[:] = record["capacity"]
        base = record["base"].copy()
        base["state"] = np.asarray(base["state"])
        restore(c, base)
        # Forward recomputes solver data. Retain the exact previous sensory sample.
        site.body.data.sensordata[:] = record["sensors"]
        c.phase, c.quiet = record["phase"], record["quiet"]
        if c.phase == "rise":
            c.plan, c.index = np.asarray(record["plan"]), record["index"]
        return site


class World:
    def __init__(
        self,
        pool,
        threads=4,
        *,
        n=2,
        seed=100,
        topology="chain",
        columns=None,
        radius=1,
        strength=0.12,
        delay=0.3,
        stagger=8.0,
        mass=50.0,
        slope=9.0,
        record=False,
    ):
        self.pool, self.threads = pool, threads
        self.tick = 0
        self.sites = {}
        self.network = Network()
        self.events = []
        self.record = record
        self.frames = []
        self.playback = False
        for i in range(n):
            warmup = int(np.random.default_rng([seed + i, 91]).integers(ticks(stagger) + 1))
            self.add(i, seed + i, mass=mass, slope=slope, warmup=warmup)
        if n:
            self.network.wire(edges(n, topology, columns, radius=radius), strength, ticks(delay))

    def log(self, kind, **data):
        self.events.append(dict(tick=self.tick, kind=kind, **data))

    def add(self, i, seed, *, mass=50.0, slope=9.0, warmup=0):
        if i in self.sites:
            raise ValueError("Occupied site")
        site = Site(seed, mass, slope, warmup)
        site.build(self.pool, self.threads)
        for k in range(warmup):
            if (warmup - k) % STRIDE == 0:
                site.primer.append(site.sense().tolist())
            event = site.advance(None, 0.0)
            if event:
                self.events.append(dict(tick=self.tick + k - warmup, site=i, **event, prelude=True))
            if site.terminal:
                break
        self.sites[i] = site
        self.log("add", site=i, seed=seed, warmup=warmup, slope=slope)

    def remove(self, i):
        del self.sites[i]
        self.network.links = {k: v for k, v in self.network.links.items() if i not in k}
        for t, arrivals in self.network.pending.items():
            self.network.pending[t] = [r for r in arrivals if r[0] != i]
        self.log("remove", site=i)

    def intervene(self, kind, i, **kw):
        """Apply immediately between decisions. Changes to edges affect future emissions."""
        if kind == "add":
            self.add(i, **kw)
            return
        if kind == "remove":
            self.remove(i)
            return
        site = self.sites[i]
        if kind == "replace":
            self.sites[i] = Site(kw["seed"], site.mass, site.slope, 0)
            self.sites[i].build(self.pool, self.threads)
        elif kind == "freeze":
            site.frozen = kw["enabled"]
        elif kind == "silence":
            site.silent = kw["enabled"]
        elif kind == "forget":
            site.memory = []
            site.primer = []
        elif kind == "capacity":
            site.capacity(kw["scale"])
        elif kind == "shock":
            if not np.isfinite(kw["amplitude"]):
                raise ValueError("Non-finite shock")
            self.network.pending[self.tick].append((i, float(kw["amplitude"]), None))
        elif kind in ("disconnect", "connect"):
            j = kw["target"]
            if j not in self.sites:
                raise ValueError("Unknown destination")
            if kind == "disconnect":
                self.network.links.pop((i, j), None)
            else:
                self.network.connect(i, j, kw["strength"], ticks(kw["delay"]))
        elif kind == "source":
            site.source = Source(**kw) if kw else None
            if site.source:
                site.source.start(site.rng, self.tick)
        else:
            raise ValueError(kind)
        self.log(kind, site=i, **kw)

    def replay(self, events):
        """Sever reciprocity, replacing even in-flight pulses with their recorded arrivals."""
        self.playback = True
        self.network.pending.clear()
        for site in self.sites.values():
            site.source = None
        for e in events:
            if e["kind"] == "arrival" and e["tick"] >= self.tick:
                self.network.pending[e["tick"]].append((e["site"], e["amplitude"], "tape"))
        self.log("replay")

    def step(self, actions=None, *, offset_scale=MAX_OFFSET):
        """Observe before calling. Apply one decision for five 50 Hz physical ticks."""
        if not 0 <= offset_scale <= 1:
            raise ValueError("Expected a normalized residual scale")
        actions = actions or {}
        rows = {}
        offsets = {}
        for i, s in self.sites.items():
            if s.terminal:
                continue
            d = s.body.data
            s.sensed = 0.0
            action = np.asarray(actions.get(i, np.zeros(ACTIONS)))
            if action.shape != (ACTIONS,) or not np.all(abs(action) <= 1):
                raise ValueError("Expected five bounded residuals")
            offsets[i] = np.repeat(action, 2) * offset_scale if i in actions else None
            rows[i] = dict(
                tick=self.tick,
                site=i,
                phase=s.cycle.phase,
                local_s=d.time,
                frozen=s.frozen,
                stone=float(d.qpos[13]),
                pitch=float(d.qpos[2]),
                head=s.body.head_height,
                action=action.tolist(),
                incoming=0.0,
                omitted=False,
                active=False,
                controls=d.ctrl.tolist(),
                palm_n=d.sensordata[[0, 3]].tolist(),
            )
        for _ in range(STRIDE):
            loads = dict.fromkeys(rows, 0.0)
            for i, amplitude, source in self.network.arrivals(self.tick):
                if i in loads:
                    loads[i] += amplitude
                    self.log("arrival", site=i, amplitude=amplitude, source=source)
            for i, row in rows.items():
                site = self.sites[i]
                if site.source:
                    amplitude, omitted = site.source.sample(site.rng, self.tick)
                    if omitted:
                        self.log("omitted", site=i)
                        row["omitted"] = True
                    if amplitude:
                        self.log("arrival", site=i, amplitude=amplitude, source="external")
                        loads[i] += amplitude
                if site.terminal or site.frozen:
                    continue
                row["active"] |= site.cycle.phase == "push" and not site.cycle.attempt.rolled_back
                site.sensed += loads[i]
                row["incoming"] += abs(loads[i])
                event = site.advance(offsets[i], loads[i])
                if event:
                    self.log(site=i, **event)
                    if event["kind"] == "landing" and not (site.silent or self.playback):
                        self.network.emit(self.tick, i, event["impulse"])
            if self.record:
                self.frames.append({i: s.body.data.qpos.copy() for i, s in self.sites.items()})
            self.tick += 1
        for i, row in rows.items():
            s = self.sites[i]
            row["progress"] = float(s.body.data.qpos[13]) - row["stone"]
            row["terminal"] = s.terminal
            row["reward"] = (
                row["progress"] - 0.01 + {"": 0.0, "no_plan": -6.0, "summit": 6.0}[s.terminal]
            )
        return rows

    def save(self, path):
        data = dict(
            tick=self.tick,
            threads=self.threads,
            playback=self.playback,
            links=[[*k, *v] for k, v in self.network.links.items()],
            pending=self.network.pending,
            echo=self.network.echo,
            sites={i: s.state() for i, s in self.sites.items()},
        )
        Path(path).write_text(json.dumps(data, default=lambda a: a.tolist(), allow_nan=False))

    @classmethod
    def load(cls, path, pool, *, record=False):
        data = json.loads(Path(path).read_text())
        world = cls(pool, data["threads"], n=0, record=record)
        world.tick = data["tick"]
        world.playback = data["playback"]
        if data.get("echo") is not None:
            world.network.set_echo(*data["echo"])
        for link in data["links"]:
            world.network.connect(*link)
        world.network.pending.update({int(t): r for t, r in data["pending"].items()})
        world.sites = {int(i): Site.load(s, pool, world.threads) for i, s in data["sites"].items()}
        return world
