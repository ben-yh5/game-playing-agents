# game-playing-agents

Self-play agents for physical racket sports (badminton, tennis, pickleball and table tennis singles), with a
3D spectator viewer.

- `sim/` JAX physics and rules. Shuttle drag (terminal velocity 6.7 m/s), tennis
  drag, Magnus lift, and a friction bounce calibrated to the ITF drop test. Also
  real court dimensions, service boxes, faults and lets, and a scripted baseline bot.
  Pickleball adds a perforated-ball drag and a drop-test-calibrated bounce, the
  kitchen (non-volley zone), the two-bounce rule and side-out scoring.
  Table tennis bounces the ball on a raised table (floor contact ends the rally), with
  strong drag and spin, serves that touch both courts, obstruction and games to 11.
- `sim/team_env.py` team sports with N players a side: futsal-like soccer 3v3 (28 x 16 m,
  futsal goals and keepers) inside boards, with
  rolling friction, posts, tackles and a stopped clock over two 3-minute halves; and beach
  volleyball 2v2 (8 x 16 m, 2.43 m net) with three touches, double contact, antennae, net
  touches, blocks, rotating servers and sets to 21/15; and FIBA 3x3 basketball (15 x 11 m half
  court, one basket with a torus rim, backboard and net, real dribble bounces, 12 s shot clock,
  1 and 2 pointers, clearing behind the arc, games to 21 or 10 minutes) with physical shots whose
  noise grows with distance, defender pressure and movement. `sim/team_scripted.py` has
  hand-written team strategies for all three.
- `server/` websocket server that runs the sim live and streams 60 Hz frames.
- `viewer/` Vite + Three.js viewer: indoor hall, free-fly camera, playback, training dashboard.
- `train/` PPO self-play against a pool of past snapshots.
- `runs/` checkpoints and `metrics.jsonl` per training run (gitignored).

## Run

```bash
uv sync
uv run python -m server.app          # ws://localhost:8777
npm --prefix viewer install
npm --prefix viewer run dev          # http://localhost:5173
```

## Train

```bash
uv run python -m train.ppo --sport tennis --name tennis-v1
uv run python -m train.ppo --sport badminton --name badminton-v1
uv run python -m train.ppo --sport pickleball --name pickleball-v1
uv run python -m train.ppo --sport table_tennis --name table-tennis-v1
```

Every option in `train/ppo.py:Config` is a flag (e.g. `--num-envs 512 --updates 500`).
Checkpoints appear in the viewer's agent pickers as `<run>/ckpt_<update>`.

## Tests

```bash
uv run pytest
```

## Run on a GPU desktop over Tailscale

Training and the site run on the desktop; any device on your tailnet just opens a URL.

```bash
# on the desktop (Linux or WSL2, NVIDIA driver installed)
uv sync --extra cuda
npm --prefix viewer install && npm --prefix viewer run build
uv run python -m server.app                          # sim server on localhost:8777
tailscale serve --bg --set-path /ws http://localhost:8777
tailscale serve --bg --set-path / "$PWD/viewer/dist"
```

Then open `https://<desktop>.<tailnet>.ts.net` anywhere on the tailnet. The page talks to the
server over `wss://…/ws` on the same address. Use `serve`, never `funnel`: the server has no
login and can start training runs. The viewer's live match runs on the CPU; tournaments use the GPU.
