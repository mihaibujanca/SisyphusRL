"""Short, continuous tests of what can reverse the Classic climb in 2D."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .humanoid import Humanoid
from .push import PushController, prepare_push, reset_contact
from .transfer import transfer_scene

CASES = ("control", "fatigue", "eccentric", "force", "steeper", "collapse", "slip", "combined")
# Stable public names for the selected takes. Preserve the A–H experiment keys.
MODES = {
    "normal": "control",
    "fatigue": "fatigue",
    "divine": "force",
    "slip": "slip",
    "combined": "combined",
}
MASS = 38.0
SLOPE = 9.0
STEEP_START = 4.21
RADIUS = 0.75
DURATION = 12.4


def _surface(root, parent, name, x, z, width, angle=0.0):
    """Add a solid strip starting at (x, z) with the same rolling contact as the floor."""
    c, s = np.cos(angle), np.sin(angle)
    depth = 0.2
    cx = x + width * c / 2 + depth * s
    cz = z + width * s / 2 - depth * c
    ET.SubElement(
        parent,
        "geom",
        name=name,
        type="box",
        pos=f"{cx} 0 {cz}",
        size=f"{width / 2} 4 {depth}",
        euler=f"0 {-angle} 0",
        material="grid",
        conaffinity="1",
    )
    contact = root.find("contact")
    props = contact.find("pair[@geom1='floor']").attrib.copy()
    props["geom1"] = name
    ET.SubElement(contact, "pair", **props)
    return x + c * width, z + s * width


def _hill(root, slope):
    # Gravity sets the base incline. Keep the extra steepening and a level summit.
    world = root.find("worldbody")
    x, z = STEEP_START, 0.0
    for i, angle in enumerate((2.8, 5.6, 8.4)):
        x, z = _surface(root, world, f"incline{i}", x, z, 0.48, np.radians(angle))
    _surface(root, world, "summit", x, z, 4.0, np.radians(-slope))


def _shelf(root):
    world = root.find("worldbody")
    world.find("geom[@name='floor']").set("pos", "0 0 -0.5")
    _surface(root, world, "lower", -12.0, 0.0, 15.2)
    _surface(root, world, "upper", 4.2, 0.0, 12.0)
    slab = ET.SubElement(world, "body", name="slab", mocap="true")
    _surface(root, slab, "shelf", 3.2, 0.0, 1.0)


def make_body(case, *, mass=MASS, slope=SLOPE, seed=None):
    if not 0 <= slope < 90:
        raise ValueError("The base slope must be in [0, 90) degrees")
    case = MODES.get(case, case)
    if case not in CASES:
        raise ValueError(f"Unknown scenario {case}")
    root = transfer_scene(hand_sensors=True, mass=mass)
    if case in ("steeper", "combined"):
        _hill(root, slope)
    if case == "collapse":
        _shelf(root)
    if case == "eccentric":
        # Same spherical collision shape. Start with the heavy side downhill.
        ball = root.find(".//body[@name='ball']")
        inertia = 0.4 * mass * RADIUS**2
        ET.SubElement(
            ball,
            "inertial",
            pos="-.04 0 0",
            mass=str(mass),
            diaginertia=" ".join([str(inertia)] * 3),
        )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    body = prepare_push(Humanoid(model))
    if seed is not None:
        offsets = np.random.default_rng(seed).uniform(-1, 1, 2)
        reset_contact(body, 0.72 + 0.12 * offsets[0], 0.95 + 0.1 * offsets[1])
    if slope != SLOPE:
        # Tilt after reset so matched trials have identical starting poses and
        # Classic uses its trained observation centre and neutral motor targets.
        delta = np.radians(slope - SLOPE)
        c, s = np.cos(delta), np.sin(delta)
        x, _, z = model.opt.gravity
        model.opt.gravity[:] = x * c + z * s, 0.0, z * c - x * s
        mujoco.mj_forward(model, body.data)
    return body


class Attempt:
    """The world changes. No change of policy, state resets or scripted reactions."""

    def __init__(self, case, seed=None, *, mass=MASS, slope=SLOPE):
        self.case = MODES.get(case, case)
        self.slope = slope
        self.body = make_body(self.case, mass=mass, slope=slope, seed=seed)
        self.actor = PushController(self.body, "classic")
        self.start = self.body.data.qpos[13]
        self.peak = self.work = 0.0
        self.trigger = None
        self.capacity = self.body.model.actuator_forcerange.copy()
        self.surfaces = self.body.model.geom_bodyid != self.body.model.body("ball").id

    @property
    def rolled_back(self):
        return self.peak > 2.0 and self.body.data.qpos[13] < self.start + self.peak - 0.33

    def climb_step(self):
        """Re-arm slip only on the upper hill, even if a rise took us below x=0."""
        if self.body.data.qpos[13] < 3.0:
            self.actor.step()
        else:
            self.step()

    def step(self):
        b = self.body
        m, d = b.model, b.data
        x = d.qpos[13] - self.start
        self.peak = max(self.peak, x)
        if self.case == "fatigue":
            # Simple work budget, sampled at the 50 Hz control rate.
            self.work += b.dt * np.maximum(d.actuator_force * d.actuator_velocity, 0).sum()
            m.actuator_forcerange[:] = self.capacity * max(0.06, 1 - self.work / 1200.0)
        elif self.case == "force":
            if self.trigger is None and x >= 3.6:
                self.trigger = d.time
            if self.trigger is not None:
                elapsed = d.time - self.trigger
                d.qfrc_applied[13] = -190 * np.clip(min(elapsed / 2, (4 - elapsed) / 0.4), 0, 1)
        elif self.case == "collapse":
            # Kinematic failure of a section of ground under the leading foot.
            if self.trigger is None and any(d.geom(f"foot_{s}").xpos[0] > 3.55 for s in "lr"):
                self.trigger = d.time
            if self.trigger is not None:
                d.mocap_pos[0, 2] = -min(0.32, 4.845 * (d.time - self.trigger) ** 2)
        elif self.case in ("slip", "combined"):
            # Only body-ground grip changes. Explicit pairs preserve boulder friction.
            if self.case == "slip":
                f = np.clip((self.peak - 3.0) / 1.2, 0, 1)
                friction = 1.5 + (0.15 - 1.5) * f**2 * (3 - 2 * f)
            else:
                f = np.clip((self.peak - x - 0.08) / 0.25, 0, 1)
                friction = 1.5 + (0.18 - 1.5) * f
            m.geom_friction[self.surfaces, 0] = np.minimum(
                m.geom_friction[self.surfaces, 0], friction
            )
        self.actor.step()


def simulate(case, *, seed=None, seconds=DURATION):
    attempt = Attempt(case, seed)
    b = attempt.body
    d = b.data
    frames = []
    for _ in range(round(seconds / b.dt)):
        attempt.step()
        frames.append(np.r_[d.time, d.qpos, d.qvel, d.mocap_pos.ravel()])
    return np.stack(frames), attempt.start


def summary(frames, start):
    """Distances projected onto the original incline, relative to each starting point."""
    t, pelvis, ball = frames[:, 0], frames[:, 1], frames[:, 14] - start
    peak = ball.argmax()
    back = np.flatnonzero((ball <= 0.0) & (t > t[peak]))
    together = back.size > 0 and pelvis[back[0]] <= 0 and frames[back[0], 14] > pelvis[back[0]]
    return dict(
        peak_s=t[peak],
        peak_m=ball[peak],
        final_m=ball[-1],
        return_s=t[back[0]] if back.size else None,
        together=bool(together),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--trials", type=int, default=0, help="Extra 16 s starts with varied arm poses"
    )
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    for case in CASES:
        frames, start = simulate(case)
        np.savez(args.run / f"{case}.npz", frames=frames, start=start)
        result = summary(frames, start)
        print(
            case,
            {k: round(float(v), 2) if isinstance(v, np.floating) else v for k, v in result.items()},
        )

    if args.trials:
        for case in ("steeper", "combined", "slip", "force"):
            results = [summary(*simulate(case, seed=i, seconds=16)) for i in range(args.trials)]
            returned = sum(r["return_s"] is not None for r in results)
            shared = sum(r["together"] for r in results)
            print(f"{case}  trials={args.trials}  returned={returned}  together={shared}")


if __name__ == "__main__":
    main()
