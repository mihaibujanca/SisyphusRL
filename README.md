# SisyphusRL
![Sisyphus pushing the boulder uphill, falling with it and getting back on his feet](docs/cycle.jpg)

> One must imagine Sisyphus happy.
>
> — Albert Camus, *The Myth of Sisyphus*

SisyphusRL is an art project in which I try to formalise the last sentence
of *The Myth of Sisyphus* as a reinforcement learning problem.

Camus takes a particular interest in what goes on in Sisyphus' head on
the way down, which is roughly where I've gone in with the scissors. His
Sisyphus is pretty lucid about the whole thing, which is a good control condition. 

I'd like several Sisyphi side by side, each condemned to the
same mountain, the same boulder and the same reward function. They all
want to get the boulder to the top. None of them ever will. The gods see
to it that they keep trying.

## Simulation

The part you can run is the physical ordeal, simulated in MuJoCo.
A trained policy controls the push. After each fall a planner tests
ways of getting up in copies of the scene. The chosen manoeuvre starts
wherever Sisyphus and the boulder landed, without a reset.

The instruction to try again is hard-coded. Both replays below use the
same controller, which has no learned expectation of reaching the summit.

### Render a replay

You'll need Python 3.12, [uv](https://docs.astral.sh/uv/) and FFmpeg
with `libx264`. The trained weights are included. From the repository root,
run either command.

```sh
uv run replay.py heavy
uv run replay.py steep
```

Each command renders four falls and recoveries in one continuous take
and prints the path to the MP4 under `runs/replays/`. In `heavy`, Sisyphus
pushes 50 kg up a 9° slope. In `steep`, he pushes 38 kg up an 11° slope.

### Crowd demo

With Python 3.12 and uv, run

```sh
uv run --locked python crowd.py
```

The demo loops four Heavy recordings at staggered times to show up to
4,096 figures. Double-click a figure to follow it or press **2** for
the aerial view.

The script saves a self-contained `Sisyphus.html` under `runs/crowd/`
and opens it in your browser. Playback requires WebGL 2. Add `--no-open`
to save the file without launching the browser.

### Playground

With [Tk](https://docs.python.org/3/library/tkinter.html) installed, run

```sh
uv run --locked python playground.py
```

On macOS you can also double-click [Playground.command](Playground.command).
Press **⌘ Return** to run the example. Try changing `motor.push(4)` to
`motor.push(6.08)`, then to `motor.push(6)`. Scrub through the timeline
to inspect the movement. New commands run from the end of the simulation.

[Python API](docs/api.md) · [Replay modes](docs/replays.md) · [Motor control](docs/motor.md)

[^camus]: Albert Camus (1942). “The Myth of Sisyphus.” In *The Myth of Sisyphus and Other Essays*, translated by Justin O’Brien. Vintage International, 1991, p. 123.

[^optimism]: G. Lefebvre, M. Lebreton, F. Meyniel, S. Bourgeois-Gironde & S. Palminteri (2017). [Behavioural and neural characterization of optimistic reinforcement learning](https://doi.org/10.1038/s41562-017-0067). *Nature Human Behaviour*, 1, 0067.

[^happiness]: R. B. Rutledge, N. Skandali, P. Dayan & R. J. Dolan (2014). [A computational and neural model of momentary subjective well-being](https://doi.org/10.1073/pnas.1407535111). *Proceedings of the National Academy of Sciences*, 111(33), 12252–12257.

[^mujoco]: E. Todorov, T. Erez & Y. Tassa (2012). [MuJoCo: A physics engine for model-based control](https://doi.org/10.1109/IROS.2012.6386109). *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 5026–5033.
