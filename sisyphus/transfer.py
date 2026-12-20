"""Shared scene with the original free-rolling boulder on the incline."""

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from .humanoid import Humanoid


def transfer_scene(*, hand_sensors=False, audit=False, mass=38.):
    """Build the XML tree for the shared incline before MuJoCo compilation."""
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Boulder mass must be positive and finite")
    root = ET.parse(Path(__file__).with_name("humanoid.xml")).getroot()
    ball = ET.SubElement(root.find("worldbody"), "body", name="ball")
    for name, kind, axis in (("x", "slide", "1 0 0"), ("z", "slide", "0 0 1"),
                             ("spin", "hinge", "0 1 0")):
        ET.SubElement(ball, "joint", name=f"ball_{name}", type=kind, axis=axis,
                      attrib={"class": "free2d"})
    ET.SubElement(ball, "geom", name="ball", type="sphere", size="0.75", mass=str(mass),
                  contype="1", conaffinity="1", condim="6", friction="1.2 0.01 0.002",
                  priority="1", rgba="0.55 0.5 0.45 1")
    contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "pair", geom1="floor", geom2="ball", condim="6",
                  friction="1.2 1.2 0.01 0.002 0.002",
                  solref="0.01 1", solimp="0.9 0.95 0.001")
    for part in ("paddle", "farm", "shin"):
        for side in ("l", "r"):
            ET.SubElement(contact, "pair", geom1=f"{part}_{side}", geom2="ball",
                          friction="0.08 0.08 0.001 0.0001 0.0001")
    if hand_sensors or audit:
        sensors = ET.SubElement(root, "sensor")
        parts = ["paddle_l", "paddle_r"]
        if audit:
            parts.extend(g.get("name") for g in root.findall(".//body[@name='torso']//geom")
                         if g.get("name") not in parts)
        for part in parts:
            ET.SubElement(sensors, "contact", name=f"push_{part}", geom1=part,
                          geom2="ball", data="force", num="1", reduce="netforce")
    return root


def transfer_body(*, hand_sensors=False, audit=False, mass=38.):
    root = transfer_scene(hand_sensors=hand_sensors, audit=audit, mass=mass)
    return Humanoid(mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")))


def place(body, landing, gap):
    """Copy the fallen body. Release a resting sphere uphill with surface clearance."""
    m, d = body.model, body.data
    mujoco.mj_resetData(m, d)
    d.time = landing.time
    d.qpos[:13], d.qvel[:13], d.ctrl[:] = landing.qpos, landing.qvel, landing.ctrl
    ball = m.geom("ball").id
    d.joint("ball_z").qpos[0] = m.geom_size[ball, 0]
    lo, hi = d.qpos[0], d.qpos[0]+gap+4
    for _ in range(32):
        mid = (lo + hi) / 2
        d.joint("ball_x").qpos[0] = mid
        mujoco.mj_forward(m, d)
        dist = min(mujoco.mj_geomDistance(m, d, g, ball, gap+1, None) for g in range(1, ball))
        if dist < gap:
            lo = mid
        else:
            hi = mid
    d.joint("ball_x").qpos[0] = hi
    mujoco.mj_forward(m, d)


def touching(body):
    """Exclude ball-floor contact."""
    ball = body.model.geom("ball").id
    floor = body.model.geom("floor").id
    return any(ball in c.geom and floor not in c.geom for c in body.data.contact)
