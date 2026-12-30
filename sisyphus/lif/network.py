"""Directed edges and delayed impulses shared by both experiments."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import ceil, sqrt, isfinite


def edges(n, topology, columns=None, *, radius=1):
    if n < 1:
        raise ValueError("Empty population")
    if topology == "pair" and n != 2:
        raise ValueError("A pair requires two agents")
    if radius != 1:
        if topology != "ring" or not isinstance(radius, int) or not 1 <= radius <= n // 2:
            raise ValueError("Ring radius must be between 1 and half the population")
        # Use each unordered pair once, including diametrically opposite sites.
        return [
            (i, j) for i in range(n) for j in range(i + 1, n) if min(j - i, n - j + i) <= radius
        ]
    if topology == "complete":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if topology in ("pair", "chain", "ring"):
        links = [(i, i + 1) for i in range(n - 1)]
        if topology == "ring" and n > 2:
            links.append((n - 1, 0))
    elif topology == "grid":
        width = columns if columns is not None else ceil(sqrt(n))
        if width < 1:
            raise ValueError("Grid width must be positive")
        links = [(i, i + 1) for i in range(n - 1) if (i + 1) % width]
        links += [(i, i + width) for i in range(n - width)]
    else:
        raise ValueError(topology)
    return links


@dataclass
class Network:
    links: dict = field(default_factory=dict)
    pending: dict = field(default_factory=lambda: defaultdict(list))
    # Optional second propagation path. Its gain is relative to each edge.
    echo: tuple[float, int] | None = None

    def set_echo(self, gain, lag):
        if not isfinite(gain) or lag < 1 or int(lag) != lag:
            raise ValueError("Expected finite gain and positive integer tick lag")
        self.echo = (gain, int(lag))

    def connect(self, source, target, weight, delay):
        if source == target or delay < 1 or int(delay) != delay or not isfinite(weight):
            raise ValueError("Use distinct nodes, finite strength and positive integer tick delay")
        self.links[source, target] = weight, int(delay)

    def wire(self, pairs, weight, delay):
        for a, b in pairs:
            self.connect(a, b, weight, delay)
            self.connect(b, a, weight, delay)

    def emit(self, tick, source, magnitude):
        for (i, j), (weight, delay) in self.links.items():
            if i == source and weight * magnitude:
                self.pending[tick + delay].append((j, weight * magnitude, i))
                if self.echo is not None:
                    gain, lag = self.echo
                    if gain:
                        self.pending[tick + delay + lag].append((j, weight * magnitude * gain, i))

    def arrivals(self, tick):
        return self.pending.pop(tick, [])
