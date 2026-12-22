"""One local Python workspace driving a real Motor. No network or automatic file output."""

import ast
import traceback
from math import isfinite
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import numpy as np

from .choice import Preference
from .motor import GAITS, Motor, Result, State

EXAMPLES = {
    "Pause and resume": """# Try 6.00 and 6.08 instead of 4.
reset(seed=180)
motor.push(4)
if "pause" in motor.observe().available:
    motor.pause()
if "resume" in motor.observe().available:
    motor.resume()
if "push" in motor.observe().available:
    motor.push(5)
motor.observe()""",
    "Choose the next gait": """# Swap "braced" for "stoic".
reset(seed=300)
first = motor.push()
if first.outcome == "landed":
    rise = motor.recover("braced")
    if rise.outcome == "handoff":
        climb = motor.push()
        print("Peak in metres", climb.peak_x)
motor.observe()""",
    "Change the hill": """# Heavy uses 50 kg at 9 degrees.
reset(seed=100, mass=38, slope=11)
motor.push()
motor.observe()""",
    "Try a different rise": """style = Preference("direct", explore=0.3)
reset(seed=100, preference=style)
motor.push()
motor.recover("classic")
motor.observe()""",
    "Cross the summit": """# Try classic, low or thigh.
reset(seed=180, gait="low")
motor.push()
motor.observe()""",
}


def describe(value):
    if isinstance(value, Result):
        return (
            f"{value.action} → {value.outcome}   {value.seconds:.2f} s   {value.progress_m:+.2f} m"
        )
    if isinstance(value, State):
        actions = ", ".join(value.available) or "reset"
        return (
            f"{value.phase} at {value.time_s:.2f} s   {value.gait}\n"
            f"Stone {value.stone_x:.2f} m   {value.stone_vx:+.2f} m/s\n"
            f"Available  {actions}"
        )
    return repr(value)


class Session:
    """Execution is trusted local Python, just like running a script from the checkout."""

    def __init__(self, pool, threads):
        self.pool, self.threads = pool, threads
        self.scope = dict(
            __name__="__main__",
            reset=self.reset,
            restart=self.restart,
            Preference=Preference,
            np=np,
            GAITS=GAITS,
        )
        self.reset()

    def restart(self):
        self.reset(**self.config)

    def reset(self, seed=180, *, mass=50, slope=9, gait="classic", search_seed=0, preference=None):
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("Choose a nonnegative integer seed")
        if not isfinite(mass) or mass <= 0:
            raise ValueError("Choose a positive finite mass")
        if preference is not None and not isinstance(preference, Preference):
            raise ValueError("Choose a Preference or None")
        config = dict(
            seed=seed,
            mass=mass,
            slope=slope,
            gait=gait,
            search_seed=search_seed,
            preference=preference,
        )
        motor = Motor(self.pool, self.threads, **config, record=True)
        self.motor = self.scope["motor"] = motor
        self.config = config

    def _display(self, value):
        if value is not None:
            self.scope["_"] = value
            print(describe(value))

    def run(self, source):
        """Show bare expressions and retain assignments across successive runs."""
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            try:
                code = ast.parse(source, filename="<playground>")
                # Keep normal script semantics inside functions, loops and conditionals.
                for stmt in code.body:
                    if isinstance(stmt, ast.Expr):
                        stmt.value = ast.Call(ast.Name("_display", ast.Load()), [stmt.value], [])
                self.scope["_display"] = self._display
                exec(compile(ast.fix_missing_locations(code), "<playground>", "exec"), self.scope)
            except BaseException as exc:
                traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next, limit=-5)
            finally:
                self.scope["motor"] = self.motor
        return output.getvalue().strip()
