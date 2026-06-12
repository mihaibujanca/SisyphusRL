# SisyphusRL

A planar biped pushes a 38 kg boulder up a 9° slope, forever.

**Phase 1** (`v2-trained`): scripted strut controller + residual PPO. The world
was merciful — at the summit (x = 7.9) the boulder teleported back to the
hands. The trained policy summits 2–3 times per episode.
*Video: `sisyphus_trained_v2.mp4`*

**Phase 2** ("more Camus"): the mercy is gone. The summit approach is glassy
rock (a low-friction band in the physics — no agent can stand and push above
x = 5.9), so the boulder always stalls short of the flag and rolls back to the
chock at the foot of the hill. Reward is a ratchet: new per-attempt high-water
marks pay once, the fall is never refunded, and the summit bonus is real on
the books but unreachable by construction. The value function — trained in the
merciful world — keeps predicting a payoff that never comes.
*Video: `sisyphus_camus.mp4` (gold: what he believes; gray: what the world
pays; red: stamina).*

```bash
uv run pytest tests/test_smoke.py -q                 # the world's guarantees
uv run python scripts/run.py video --ckpt runs/doomed_v1/ckpt_<best>.pt \
    --value-ckpt runs/residual_v2/ckpt_1601536.pt \
    --overlay --caption --seconds 90 --out sisyphus_camus.mp4
```

Physics rationale: see `PHYSICS.md`. The myth: see Camus.

*Il faut imaginer Sisyphe heureux.*
