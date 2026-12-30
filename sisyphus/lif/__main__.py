"""Run frozen interventions or train a shared policy on local rewards."""

import argparse
import json
from pathlib import Path
import torch
from mujoco.rollout import Rollout
from .policy import Policy, collect, update
from .report import film, report
from .world import World, STRIDE, ticks


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run", "train"])
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--n", type=int, default=2)
    p.add_argument(
        "--topology", default="chain", choices=["pair", "chain", "ring", "grid", "complete"]
    )
    p.add_argument("--columns", type=int)
    p.add_argument("--radius", type=int, default=1, help="Ring neighbours in each direction")
    p.add_argument("--strength", type=float, default=0.12)
    p.add_argument("--delay", type=float, default=0.3)
    p.add_argument("--stagger", type=float, default=8.0)
    p.add_argument("--mass", type=float, default=50.0)
    p.add_argument("--slope", type=float, default=9.0)
    p.add_argument("--source", choices=["periodic", "quasi", "noisy", "random"])
    p.add_argument("--period", type=float, default=4.0)
    p.add_argument("--amplitude", type=float, default=12.0)
    p.add_argument("--omit", type=float, default=0.0)
    p.add_argument("--jitter", type=float, default=0.1)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--seconds", type=float, default=30.0, help="Duration or training rollout per update"
    )
    p.add_argument("--window", type=float, default=2.0, help="Coincidence window in seconds")
    run = p.add_argument_group("frozen inference")
    run.add_argument("--restore", type=Path)
    run.add_argument("--schedule", type=Path)
    run.add_argument("--replay", type=Path)
    run.add_argument("--ablate", action="store_true")
    run.add_argument("--film", action="store_true")
    train = p.add_argument_group("training")
    train.add_argument("--mode", choices=["reactive", "recurrent", "predictive"])
    train.add_argument("--updates", type=int, default=1)
    train.add_argument("--chunk", type=int, default=512)
    train.add_argument("--hidden", type=int, default=48)
    train.add_argument("--lr", type=float, default=0.0003)
    train.add_argument("--aux", type=float, default=0.2)
    return p


def decisions(seconds):
    count = ticks(seconds)
    if count % STRIDE:
        raise ValueError("Use multiples of 0.1 seconds")
    return count // STRIDE


def run(args, pool):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    folder = args.folder
    train = args.command == "train"
    if train and (args.restore or args.replay or args.schedule or args.ablate or args.film):
        raise ValueError("Interventions, replay and film require frozen inference")
    if not train and args.mode:
        raise ValueError("Supply --checkpoint for inference, omit it to run Classic")
    if args.n < 1 or args.chunk < 1 or args.updates < 1 or decisions(args.seconds) < 1:
        raise ValueError("Expected positive sizes and duration")
    policy = Policy.load(args.checkpoint) if args.checkpoint else None
    if train:
        if policy is None:
            policy = Policy(args.mode or "recurrent", args.hidden)
        elif args.mode and policy.mode != args.mode:
            raise ValueError("Checkpoint mode mismatch")
        optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    if args.restore:
        w = World.load(args.restore, pool, record=args.film)
        if w.threads != args.threads:
            raise ValueError("Match the snapshot's worker count")
        if not args.checkpoint and any(s.memory for s in w.sites.values()):
            raise ValueError("Supply the saved recurrent policy with --checkpoint")
    else:
        w = World(
            pool,
            args.threads,
            n=args.n,
            seed=args.seed,
            topology=args.topology,
            columns=args.columns,
            radius=args.radius,
            strength=args.strength,
            delay=args.delay,
            stagger=args.stagger,
            mass=args.mass,
            slope=args.slope,
            record=args.film,
        )
    if args.source:
        for i in w.sites:
            w.intervene(
                "source",
                i,
                mode=args.source,
                period=args.period,
                amplitude=args.amplitude,
                omit=args.omit,
                jitter=args.jitter,
            )
    if args.replay:
        w.replay(json.loads(args.replay.read_text()))
    start = w.tick
    links = list(w.network.links)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    w.save(folder / "start.json")
    rows = []
    steps = decisions(args.seconds)
    if train:
        for epoch in range(args.updates):
            batch, histories = collect(w, policy, steps, explore=True)
            if not batch:
                break
            rows.extend(batch)
            losses = update(policy, optimizer, w, histories, chunk=args.chunk, aux=args.aux)
            log = dict(update=epoch + 1, decisions=len(batch), **losses)
            print(log, flush=True)
            with (folder / "training.jsonl").open("a") as out:
                print(json.dumps(log), file=out)
            policy.save(folder / "policy.pt")
    else:
        schedule = json.loads(args.schedule.read_text()) if args.schedule else []
        cursor = 0
        for event in sorted(schedule, key=lambda e: e["at"]):
            at = decisions(event["at"])
            if at > steps:
                raise ValueError("Intervention after end of run")
            batch, _ = collect(w, policy, at - cursor, ablate=args.ablate)
            rows.extend(batch)
            cursor = at
            if event["kind"] == "save":
                w.save(folder / f"at-{w.tick}.json")
            else:
                w.intervene(**{k: v for k, v in event.items() if k != "at"})
        batch, _ = collect(w, policy, steps - cursor, ablate=args.ablate)
        rows.extend(batch)
    w.save(folder / "end.json")
    report(folder, w, rows, start, links, args.seed, args.window)
    if args.film:
        film(w, folder / "population.mp4")
    print(folder.resolve())


def main():
    args = parser().parse_args()
    with Rollout(nthread=args.threads) as pool:
        run(args, pool)


if __name__ == "__main__":
    main()
