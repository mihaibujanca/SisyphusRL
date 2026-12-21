"""Live recovery measurements. None of these scores select a motor plan."""

from .handoff import SUPPORT_SECONDS, Support
from .humanoid import low, upright
from .reversals import STEEP_START


def pushed_metre(x, stone, origin):
    """Same displacement and follow-through as the old check, at any pace."""
    return (stone > origin + 1.0) & (x > origin - 0.4)


def measures():
    return dict(
        up=0,
        resumed=0,
        sustained=0,
        steep=0,
        metre_s="",
        old_push="",
        stone_8s_m="",
        body_8s_m="",
        steep_s="",
        fell_s="",
        peak_x="",
        end="",
    )


class Climb:
    """Measure events from handoff. No result here feeds back into the planner."""

    def __init__(self, body):
        self.dt = body.dt
        self.support = Support(body.dt)
        self.x, self.stone = body.data.qpos[[0, 13]]
        self.peak = self.stone
        self.high = True
        self.down = self.t = 0
        self.loaded = False

    def original_check(self, body, row):
        """Historical 3.5 s cutoff for reproducing the original trials."""
        self.t += 1
        self.high &= body.head_height >= 1.0
        if self.t < round(3.5 / self.dt):
            return False
        progress = body.data.qpos[13] - self.stone
        row["progress_m"] = round(progress, 3)
        row["push"] = int(self.high and progress >= 1.0 and body.data.qpos[0] > self.stone - 0.4)
        row["outcome"] = "push" if row["push"] else "failed_push"
        return True

    def update(self, body, forces, row):
        self.t += 1
        dt, t = self.dt, self.t
        x, stone = body.data.qpos[[0, 13]]
        self.peak = max(self.peak, stone)
        row["peak_x"] = round(self.peak, 3)
        self.high &= body.head_height >= 1.0
        self.down = self.down + 1 if low(body) else 0
        self.loaded |= forces[0] + forces[3] > 10
        if t <= round(SUPPORT_SECONDS / dt):
            self.support.update(body)
            if t == round(SUPPORT_SECONDS / dt):
                row["up"] = int(self.support.up)
        if self.down >= round(0.10 / dt):
            row.update(fell_s=round(t * dt, 3), end="fell")
            return True
        if not row["metre_s"] and pushed_metre(x, stone, self.stone):
            row["metre_s"] = round(t * dt, 3)
            row["push"] = 1
        if t == round(3.5 / dt):
            row["progress_m"] = round(stone - self.stone, 3)
            row["old_push"] = int(self.high and pushed_metre(x, stone, self.stone))
        if t == round(4 / dt):
            row["resumed"] = int(self.loaded and stone > self.stone and x > self.x)
            self.mid_x, self.mid_stone = x, stone
            self.loaded = False
        if t == round(8 / dt):
            late = self.loaded and stone > self.mid_stone and x > self.mid_x
            row.update(
                stone_8s_m=round(stone - self.stone, 3),
                body_8s_m=round(x - self.x, 3),
                sustained=int(row["resumed"] and late),
            )
        if stone >= STEEP_START and not row["steep"]:
            row.update(steep=1, steep_s=round(t * dt, 3))
        if row["steep"] and t >= round(8 / dt):
            row["end"] = "steep"
            return True
        return False


class RecoveryMetrics:
    """Follow one executed plan from its first action through the next climb."""

    def __init__(self, row, original):
        self.row = row
        self.original = original
        self.up_steps = self.contact_steps = self.rise_steps = 0
        self.climb = None

    def update(self, body, forces, phase):
        """Return True when the observation window closes."""
        row = self.row
        self.up_steps = self.up_steps + 1 if upright(body) else 0
        if self.up_steps >= round(0.30 / body.dt):
            row["upright"] = 1

        # The last rise action already changes the phase to push.
        if self.climb is None:
            self.rise_steps += 1
            if body.data.sensordata[0] + body.data.sensordata[3] > 10:
                self.contact_steps += 1
            if phase == "push":
                row["rise_s"] = round(self.rise_steps * body.dt, 3)
                row["palm_fraction"] = round(self.contact_steps / self.rise_steps, 3)
                self.climb = Climb(body)
            return False

        if self.original:
            return self.climb.original_check(body, row)
        if self.climb.update(body, forces, row):
            row["outcome"] = row["end"]
            return True
        return False

    def timeout(self):
        if self.climb is None:
            self.row["outcome"] = "timeout_rise"
        else:
            self.row["outcome"] = "timeout"
            if not self.original:
                self.row["end"] = "timeout"
