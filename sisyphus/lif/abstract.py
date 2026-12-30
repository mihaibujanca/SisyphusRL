"""Leaky integrate-and-fire population. Only NumPy is needed for simulation."""

from dataclasses import dataclass
import numpy as np
from .network import Network, edges


@dataclass(frozen=True)
class Parameters:
    n: int = 16
    topology: str = "ring"
    columns: int | None = None
    dt: float = 0.01
    seconds: float = 60.0
    frequency: float = 0.5
    spread: float = 0.05
    tau: float = 2.0
    threshold: float = 1.0
    reset: float = 0.0
    refractory: float = 0.4
    strength: float = 0.15
    delay: float = 0.06
    noise: float = 0.005
    seed: int = 100
    radius: int = 1


def simulate(p: Parameters, *, frequencies=None, initial=None):
    network = Network()
    pairs = edges(p.n, p.topology, p.columns, radius=p.radius)
    if not (
        p.seconds >= p.dt > 0
        and p.tau > 0
        and p.delay >= p.dt
        and p.refractory >= 0
        and p.threshold > p.reset
        and p.noise >= 0
        and 0 <= p.spread < 1
    ):
        raise ValueError("Invalid LIF parameters (minimum delay is one tick)")
    network.wire(pairs, p.strength, round(p.delay / p.dt))
    rng = np.random.default_rng(p.seed)
    if frequencies is None:
        frequencies = p.frequency * rng.uniform(1 - p.spread, 1 + p.spread, p.n)
    hz = np.broadcast_to(np.asarray(frequencies, dtype=float), (p.n,))
    dead = round(p.refractory / p.dt)
    if not np.all((hz > 0) & (hz <= 1 / ((dead + 1) * p.dt))):
        raise ValueError("Period must include refractory time and at least one integration tick")
    # Choose the constant current whose noiseless solution hits threshold
    # after exactly the active portion of the requested free-running period.
    active = 1 / hz - dead * p.dt
    drive = (p.threshold - p.reset) / -np.expm1(-active / p.tau)
    gain = -np.expm1(-p.dt / p.tau)
    age = rng.uniform(0, 1 / hz)
    remaining = np.rint(np.maximum(0, age - active) / p.dt).astype(int)
    v = p.reset + drive * -np.expm1(-np.where(age < active, age, 0) / p.tau)
    if initial is not None:
        v[:] = initial
        remaining[:] = 0
    ticks = round(p.seconds / p.dt)
    voltage = np.empty((ticks + 1, p.n))
    voltage[0] = v
    spikes = np.zeros_like(voltage, dtype=bool)
    for t in range(1, ticks + 1):
        ready = remaining == 0
        remaining[~ready] -= 1
        v += gain * (drive + p.reset - v)
        if p.noise:
            v += p.noise * np.sqrt(p.dt) * rng.standard_normal(p.n)
        for target, amplitude, _ in network.arrivals(t):
            v[target] += amplitude
        v[~ready] = p.reset
        fired = v >= p.threshold - 1e-12 * (p.threshold - p.reset)
        spikes[t] = fired
        for source in np.flatnonzero(fired):
            network.emit(t, source, 1.0)
        remaining[fired] = dead
        v[fired] = p.reset
        voltage[t] = v
    return dict(time=np.arange(ticks + 1) * p.dt, voltage=voltage, spikes=spikes, hz=hz)
