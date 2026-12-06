# game-playing-agents

Simulated bots playing racket sports (badminton, tennis and table tennis singles) and team sports
(soccer 3v3, beach volleyball, 3x3 basketball), with a 3D site to watch them, run knockout
tournaments and make your own bots.

- `sim/` JAX physics and rules. Shuttle drag (terminal velocity 6.7 m/s), tennis
  drag, Magnus lift, and a friction bounce calibrated to the ITF drop test. Also
  real court dimensions, service boxes, faults and lets, and a scripted baseline bot.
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
- `server/` websocket server that runs matches live and streams 60 Hz frames. Bots
  (`server/bots.py`): random ones drawn from an id, starting from styles evolved in earlier
  tournaments (`sim/good_styles.json`), and your own (`server/custom.py`). Each sport has a pool
  of rated random bots (`server/pool.py`, rated against the baseline bot) for even matchups and
  tournament fields; tournaments (`server/tournament.py`) play 16 bots in knockout rounds of short
  matches in worker processes and save every match for replay.
- `viewer/` Vite + Three.js viewer: Live (an even matchup), Tournament (brackets and replays) and
  Your bots (make and edit bots).
- `runs/` (gitignored): `bots.json` (your bots), `pool/`, `tournaments/`.

## Run

The site needs no server: the sim is ported to TypeScript (`viewer/src/sim`) and runs in the page,
in a worker that answers the same messages as the Python server (`viewer/src/local`). Your bots and
tournaments stay in the browser (IndexedDB); a tournament replay plays its match again from the seed.

```bash
npm --prefix viewer install
npm --prefix viewer run dev          # http://localhost:5173
```

Against the Python sim server instead (the JAX sim stays the reference, and has the rated pools):

```bash
uv sync
uv run python -m server.app          # ws://localhost:8777
# then open http://localhost:5173/?server=ws://localhost:8777
```

`npm run build` in `viewer/` makes the static site (`viewer/dist`); `.github/workflows/pages.yml`
publishes it to GitHub Pages on every push to main (Settings > Pages > Source: GitHub Actions).

Rate each sport's pool of random bots (a few minutes on a GPU; rerun after changing the sim):

```bash
uv run python -m server.pool
```

## Tests

```bash
uv run pytest
```

The TypeScript sim against the Python one, step by step, and a full match of every sport:

```bash
uv run python scripts/parity.py && uv run python scripts/team_parity.py
cd viewer && npm run check:parity && npm run check:team-parity && npm run check:matches
```

## Run on a GPU desktop over Tailscale

The site runs on the desktop; any device on your tailnet just opens a URL. `scripts/deploy.sh`
copies the code there, restarts the site and re-rates the pools (`DEPLOY_HOST=<desktop> scripts/deploy.sh`).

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
login. Matches run on the CPU; rating the pools uses the GPU.
