"""Hand-written player: chase the predicted landing spot, aim with a solver.

How it plays is set by a style: numbers in [0, 1] (0.5 is the baseline bot, the fixed
yardstick in tournaments). Styles are what style tournaments evolve.
  aggression  how often it goes for an attacking shot (smash, speed-up, winner) when it can
  power       pace on its shots (faster is harder to return, and less accurate)
  margin      how far inside the lines and above the net it aims (safe vs painting lines)
  touch       how often it plays short (drops, dinks, pushes) instead of deep
  width       how wide it aims, toward the sidelines
  position    where it waits: deep behind the baseline (0) or up toward the net (1)

Tennis and table tennis players can instead be given a tactic (an RL player's plan, numbers in
[-1, 1]); it replaces the shot choice and the waiting spot, and the body still moves and swings
as above. Tennis (TACTICS["tennis"]):
  depth   where the shot lands: short (-1, a drop), mid-court (0) or at the baseline (1)
  side    across the court, left sideline (-1) to right sideline (1); for a serve, toward the T or wide
  pace    soft (-1) to flat out (1)
  height  how high it clears the net: skimming the tape (-1) to a high loopy ball (1)
  wait    where it waits: well behind the baseline (-1) to inside the service line (1)
Table tennis (TACTICS["table_tennis"]): depth, side and pace as for tennis (pace up to a smash),
  spin    heavy backspin (-1) to heavy topspin (1)
  wait    leans where it waits: back (-1) or in (1) from where it has time to react (see _tt_wait)
Serves keep to the range of the bot's own serves (which the bot returns).
"""
from functools import partial

import jax
import jax.numpy as jnp

from . import env
from .sports import Sport

STYLE = ("aggression", "power", "margin", "touch", "width", "position")
TACTICS = {"tennis": ("depth", "side", "pace", "height", "wait"),
           "table_tennis": ("depth", "side", "pace", "spin", "wait")}
DEFAULT_STYLE = jnp.full(len(STYLE), 0.5)
AGG, POW, MAR, TOU, WID, POS = range(len(STYLE))
DEADBAND = 0.12          # closer than this to where it wants to be, a player stands still

N_ELEV = 13                                  # coarse aim search, then a finer one around the pick
_GRID = jnp.linspace(-1.0, 1.0, N_ELEV)
_FINE = jnp.linspace(-1.0, 1.0, 9)


def _solve_elevation(sp: Sport, contact, a, m, target_dist, serve, clearance, down=False, own_first=False):
    """Pick the elevation action that lands closest to target_dist past the net.

    own_first (table tennis serve): the ball must first touch the server's own court, and
    target_dist is for the bounce after that."""
    def land(e):
        aa = a.at[5].set(e)
        vel, w, _ = env.shot(sp, aa, m, contact[2], 0.0, 0.0, None, serve, noise=False)
        if not own_first:
            x, _, _, zm = env.predict_landing(sp, contact, vel, w)
            return x * m, zm
        p, v, land1, _ = env.fly_to_contact(sp, contact, vel, w)
        v2, w2 = env.floor_bounce(sp, v, w)
        x, _, _, zm = env.predict_landing(sp, p, v2, w2)
        x1 = land1[0] * m
        on_own = (x1 < -0.15) & (x1 > -sp.half + 0.05) & (jnp.abs(land1[1]) < sp.hw - 0.05)
        return x * m, jnp.where(on_own, zm, -1.0)

    def best(grid):
        xs, zms = jax.vmap(land)(grid)
        blocked = (zms < clearance) | (xs < 0.3)    # into the net, or never crosses it
        cost = jnp.abs(xs - target_dist) + jnp.where(blocked, 100.0, 0.0)
        # smash: prefer a downward shot, if one clears the net
        can_down = (~blocked & (grid <= -0.2)).any()
        cost = cost + jnp.where(down & can_down & (grid > -0.2), 50.0, 0.0)
        return grid[jnp.argmin(cost)]

    coarse = best(_GRID)
    step = _GRID[1] - _GRID[0]
    return best(jnp.clip(coarse + _FINE * step, -1.0, 1.0))   # refine around the coarse pick


FLIGHT_DT, FLIGHT_N = 0.025, 48              # a ball's flight is looked ahead 1.2 s
MOVE_T = 0.3                                 # time to get moving to a new shot and set for it (s)


def _flight(sp: Sport, pos, vel, spin):
    """(FLIGHT_N, 3) ball positions every FLIGHT_DT, ignoring anything it may hit."""
    def body(c, _):
        p, v = c
        a = env.ball_accel(sp, v, spin)
        s = jnp.linalg.norm(v)
        v = (v + (a + sp.drag_k * s * v) * FLIGHT_DT) / (1.0 + sp.drag_k * s * FLIGHT_DT)
        return (p + v * FLIGHT_DT, v), p + v * FLIGHT_DT
    return jax.lax.scan(body, (pos, vel), None, length=FLIGHT_N)[1]


def _meet(sp: Sport, st, i, ball, vel, spin, bounced, me, off, cz, radius, vmax, z_lo,
          volley_x=(1.0, 0.0), after=True, smash_h=99.0):
    """Where to stand to meet an incoming ball (own frame), and whether it is letting it rise to smash it.

    The earliest point of the ball's flight that the player can get to in time and strike (within
    reach, above z_lo), so a fast ball is met farther back and a slow one early. Points before the
    ball lands (volleys, and every shot in badminton) count only where the player would stand between
    volley_x = (lo, hi) along the court; points after its bounce only if after. A ball that will rise
    more than smash_h above the table close to it (table tennis) is let up and smashed.
    ball, vel, spin: what the player sees (world frame); bounced: it has bounced on our side already;
    off: the hitting zone's offset from the feet."""
    m = env.M[i]
    p, v, land, _ = env.fly_to_contact(sp, ball, vel, spin)
    v2, w2 = env.floor_bounce(sp, v, spin)
    t1 = FLIGHT_DT * jnp.arange(1, FLIGHT_N + 1)
    # from now (before it lands, or after its bounce if it has bounced), then after the coming bounce
    ps = jnp.concatenate([_flight(sp, ball, vel, spin), _flight(sp, p, v2, w2)])
    t = jnp.concatenate([t1, land[2] + t1])
    first = jnp.arange(2 * FLIGHT_N) < FLIGHT_N
    pre = first & ~bounced & (t < land[2])
    post = jnp.where(first, bounced, ~bounced) & after
    t_land = jnp.where(bounced, 0.0, land[2])
    xy = (ps[:, :2] + st.misread[i] * st.body[i, 4] * jnp.clip(t_land, 0.0, 2.0)) * m    # its own read of it
    stand = xy - off + jnp.array([-0.3, 0.0])
    stand = stand.at[:, 0].set(jnp.minimum(stand[:, 0], -sp.p_x_min))                   # feet on our side
    valid = post | (pre & (stand[:, 0] > volley_x[0]) & (stand[:, 0] < volley_x[1]))
    reach = jnp.sqrt(jnp.sum((xy - stand - off) ** 2, 1) + (ps[:, 2] - cz) ** 2) < 0.85 * radius
    d = jnp.linalg.norm(stand - me, axis=1)
    need = jnp.where(d < 2 * DEADBAND, 0.0, d / vmax + 0.5 * vmax / sp.p_amax)      # run there, speeding up first
    hittable = valid & reach & (ps[:, 2] > z_lo)
    ok = (need <= t) & hittable
    smash = ok & (ps[:, 2] - sp.table_z > smash_h) & (stand[:, 0] > -sp.half - 1.5)
    first_of = lambda c: jnp.argmin(jnp.where(c, t, 1e9))
    late = jnp.where(hittable, need - t, 1e3)                # none in time: the one it is least late for
    k = jnp.where(smash.any(), first_of(smash), jnp.where(ok.any(), first_of(ok), jnp.argmin(late)))
    return stand[k], smash.any()


def _tt_wait(sp: Sport, st, i, ball, vel, spin, react):
    """How far from the end line to wait for the opponent's next shot (own frame x): back far enough to
    react and get to it. How hard they can hit it depends on how high our ball sits up for them."""
    m = env.M[i]
    mine = (st.last_hitter == i) & (st.phase == env.RALLY)
    p, v, land, _ = env.fly_to_contact(sp, ball, vel, spin)
    v2, _ = env.floor_bounce(sp, v, spin)
    bounced = (ball[0] * m > 0) & (st.bounces >= jnp.where(st.is_serve, 2, 1))     # on their court already
    rise = jnp.where(bounced, ball[2] - sp.table_z + jnp.maximum(vel[2], 0.0) ** 2 / (2 * env.G),
                     jnp.where(land[0] * m > 0, v2[2] ** 2 / (2 * env.G), 0.2))
    rise = jnp.where(mine, rise, 0.2)                 # until we have hit (or before it heads their way): a drive
    pace = jnp.interp(rise, jnp.array([0.3, 0.6]), jnp.array([9.0, 20.0]))   # a drive up to a smash
    # the distance a ball struck at that pace covers (quadratic drag) while we react and move
    reach_t = react + MOVE_T
    dist = jnp.log1p(sp.drag_k * pace * reach_t) / sp.drag_k
    their = st.p_pos[1 - i, 0] * m - 0.3                                   # where they will meet it
    return jnp.clip(their - dist - 0.3, -(sp.half + sp.x_back) + 0.3, -sp.half - 0.2)


def _lv(x, lo, mid, hi):
    """Style value x in [0, 1] -> lo at 0, mid at 0.5 (the baseline bot), hi at 1."""
    return jnp.where(x < 0.5, lo + (mid - lo) * 2.0 * x, mid + (hi - mid) * (2.0 * x - 1.0))


def action(sp: Sport, st: env.State, i: int, key, style=None, tactic=None):
    if tactic is not None:
        assert sp.name in TACTICS, f"no tactics for {sp.name}"
        # hgt is spin for table tennis
        dep, sid, pac, hgt, wai = ((jnp.clip(tactic[j], -1.0, 1.0) + 1.0) * 0.5 for j in range(env.TACTIC_DIM))
    s = DEFAULT_STYLE if style is None else jnp.asarray(style)
    agg, pw, mar, tou, wid, pos = (s[j] for j in range(len(STYLE)))
    m = env.M[i]
    me = st.p_pos[i] * m
    # what this player perceives: late to react to a new shot, and its own read of the landing
    seen, seen_v, seen_w, _, _, seen_pred = env.perceive(st, i)
    ball = seen * jnp.array([m, m, 1.0])
    bvel = seen_v * jnp.array([m, m, 1.0])
    pred = seen_pred[:2] * m
    serving = (st.phase == env.SERVE) & (st.server == i)
    incoming = (st.phase == env.RALLY) & (st.last_hitter != i) & ~st.grounded
    pickle = sp.kitchen > 0
    tt = sp.table_z > 0
    if tt:
        # the ball must touch our court first: twice for a serve (server's court, then ours)
        before = st.bounces < jnp.where(st.is_serve, 2, 1)
    if pickle:
        must_bounce = (st.is_serve | st.is_return) & (st.bounces == 0)
        # volley a ball passing at a comfortable height, from behind the kitchen line
        volley = (~must_bounce & (st.bounces == 0) & (ball[0] < 0) & (ball[2] > 0.5) & (ball[2] < 1.7)
                  & (pred[0] < -sp.kitchen - 0.3))
        in_kitchen = me[0] >= -sp.kitchen

    # this player's own hitting zone (height, arm span, racket hand), in its own frame
    centre = env.reach_centre(sp, st.body, st.p_pos, st.p_z)[i] * jnp.array([m, m, 1.0])
    radius = env.reach_radius(sp, st.body)[i]

    # --- movement target
    home = jnp.array([_lv(pos, -4.2, -3.3, -2.4) if sp.floor_stops else _lv(pos, -sp.half - 2.0, -sp.half - 0.5,
                                                                             -sp.half + 1.5), 0.0])
    vmax = sp.p_vmax * (1.0 - st.body[i, 5] * jnp.clip(st.t / env.TIRE_T, 0.0, 1.0))
    meet = partial(_meet, sp, st, i, seen, seen_v, seen_w, me=me, off=centre[:2] - me, cz=centre[2],
                   radius=radius, vmax=vmax)
    let_up = jnp.array(False)
    if sp.floor_stops:
        # the shuttle is struck before it lands, as early as the player can get to it
        target, _ = meet(jnp.array(False), z_lo=0.3, volley_x=(-99.0, 0.0), after=False)
    elif pickle:
        # the server stays back until the return has bounced; everyone else plays from the kitchen line
        stay_back = (st.server == i) & ((st.phase == env.SERVE) | st.is_serve | st.is_return)
        home = jnp.where(stay_back, jnp.array([-sp.half - 0.3, 0.0]),
                         jnp.array([_lv(pos, -sp.kitchen - 1.4, -sp.kitchen - 0.4, -sp.kitchen - 0.2), 0.0]))
        # volleyed only from behind the kitchen line, and not the serve or its return
        target, _ = meet(st.bounces >= 1, z_lo=0.2,
                         volley_x=(-99.0, jnp.where(must_bounce, -99.0, -sp.kitchen - 0.2)))
    elif tt:
        # wait where there is time to react to their next shot (a style or plan leans nearer or farther)
        lean = _lv(wai, -0.8, 0.0, 0.6) if tactic is not None else _lv(pos, -0.6, 0.0, 0.4)
        wait_x = _tt_wait(sp, st, i, seen, seen_v, seen_w, st.body[i, 3]) + lean
        home = jnp.array([jnp.minimum(wait_x, -sp.half - 0.2), 0.0])
        target, let_up = meet(~before, z_lo=0.35, smash_h=_lv(agg, 0.6, 0.45, 0.32))
    else:
        if tactic is not None:
            home = jnp.array([_lv(wai, -sp.half - 2.0, -sp.half - 0.5, -6.0), 0.0])
        # volleys from inside the service line (a serve must bounce)
        target, _ = meet(st.bounces >= 1, z_lo=0.3, volley_x=(jnp.where(st.is_serve, 99.0, -6.5), 0.0))
    target = jnp.where(incoming & (pred[0] < 0.5), target, home)
    gap = target - me
    des = jnp.where(jnp.linalg.norm(gap) < DEADBAND, 0.0, gap * 3.0 / sp.p_vmax)

    # --- shot choice
    k1, k2 = jax.random.split(jax.random.fold_in(key, i))
    if sp.floor_stops:
        deep = jax.random.bernoulli(k1, _lv(tou, 0.9, 0.6, 0.25))
        smash = ((ball[2] > _lv(agg, 2.5, 2.1, 1.9)) & (me[0] > -4.5)
                 & jax.random.bernoulli(jax.random.fold_in(k1, 7), _lv(agg, 0.2, 0.8, 1.0)))
        tx = jnp.where(smash, 3.5, jnp.where(deep, _lv(mar, 6.4, 5.8, 5.3), _lv(mar, 2.3, 2.7, 3.2)))
        y_max = _lv(wid, 0.6, 1.8, 2.4) * _lv(mar, 1.08, 1.0, 0.85)
        ty = jax.random.uniform(k2, (), minval=-y_max, maxval=y_max)
        speed = jnp.where(smash, _lv(pw, 0.5, 0.7, 0.95), jnp.where(deep, _lv(pw, 0.25, 0.45, 0.7), 0.05))
    elif pickle:
        k3, k4 = jax.random.split(jax.random.fold_in(k1, 3))
        at_net = me[0] > -sp.kitchen - 1.0
        low = ball[2] < sp.net_center + 0.15
        drop = jax.random.bernoulli(k3, _lv(tou, 0.15, 0.45, 0.8))
        # only a ball above the knee can be sped up without flying long
        speed_up = jax.random.bernoulli(jax.random.fold_in(k3, 1), _lv(agg, 0.15, 0.5, 0.85)) & (ball[2] > 0.55)
        # dink (now and then speed it up) or drop into the kitchen; drive or put away high balls
        soft = jnp.where(at_net, low & ~speed_up, drop)
        tx = jnp.where(soft, jax.random.uniform(k4, (), minval=_lv(mar, 0.4, 0.6, 1.0), maxval=2.6),
                       jax.random.uniform(k4, (), minval=4.0, maxval=_lv(mar, 6.4, 5.9, 5.3)))
        y_max = _lv(wid, 0.8, 2.3, 2.8) * _lv(mar, 1.08, 1.0, 0.85)
        ty = jax.random.uniform(k2, (), minval=-y_max, maxval=y_max)
        # soft shots: about the 45-degree speed for the distance, plus a margin for drag
        v_soft = 1.25 * jnp.sqrt(env.G * (tx - ball[0]))
        # speed-ups ~42 mph, drives ~38-45 mph (pro drives run roughly 40-60 mph)
        dv = _lv(pw, -3.0, 0.0, 3.0)
        v = jnp.where(soft, v_soft, jnp.where(at_net, 19.0, jax.random.uniform(k3, (), minval=17.0, maxval=20.0)) + dv)
        hz = jnp.clip((ball[2] - sp.hit_low_z) / (sp.hit_high_z - sp.hit_low_z), 0.0, 1.0)
        vmax = sp.hit_vmax_low + (sp.hit_vmax_high - sp.hit_vmax_low) * hz
        speed = 2.0 * (v - sp.hit_vmin) / (vmax - sp.hit_vmin) - 1.0
        smash = jnp.array(False)
    elif tt:
        k3, k4, k5 = jax.random.split(jax.random.fold_in(k1, 5), 3)
        h = ball[2] - sp.table_z
        back = jnp.maximum(-me[0] - sp.half - 0.8, 0.0)       # how far back past arm's length of the table
        # far from the table a ball is lifted high and deep (a lob) rather than driven or smashed
        smash = ((h > _lv(agg, 0.6, 0.45, 0.32) - 0.05) & (back < 0.7)
                 & jax.random.bernoulli(k3, _lv(agg, 0.3, 0.7, 0.95)))
        # a low ball over the table is pushed back with backspin; otherwise drive with topspin
        push = (h < 0.2) & (ball[0] > -sp.half + 0.2) & jax.random.bernoulli(k4, _lv(tou, 0.25, 0.6, 0.9))
        tx = jnp.where(push, jax.random.uniform(k5, (), minval=0.5, maxval=1.1),
                       jax.random.uniform(k5, (), minval=0.8, maxval=_lv(mar, 1.3, 1.2, 1.0)))
        y_max = _lv(wid, 0.25, 0.55, 0.68) * _lv(mar, 1.08, 1.0, 0.85)
        ty = jax.random.uniform(k2, (), minval=-y_max, maxval=y_max)
        dv = _lv(pw, -2.5, 0.0, 2.5)
        v = jnp.where(smash, 18.0 + dv, jnp.where(push, 4.0, jax.random.uniform(k3, (), minval=7.0, maxval=11.0) + dv))
        w = jnp.where(smash, 200.0, jnp.where(push, -300.0, jax.random.uniform(k4, (), minval=300.0, maxval=650.0)))
        hz = jnp.clip((ball[2] - sp.hit_low_z) / (sp.hit_high_z - sp.hit_low_z), 0.0, 1.0)
        vmax = sp.hit_vmax_low + (sp.hit_vmax_high - sp.hit_vmax_low) * hz
        speed = 2.0 * (v - sp.hit_vmin) / (vmax - sp.hit_vmin) - 1.0
        if tactic is not None:
            tx = _lv(dep, 0.5, 0.9, 1.3)
            ty = _lv(sid, -0.68, 0.0, 0.68)
            v = _lv(pac, 4.0, 9.0, 20.0)
            v = v - (v - 4.0) * jnp.clip((0.9 - tx) / 0.4, 0.0, 1.0)     # a short ball has to be soft
            w = _lv(hgt, -300.0, 300.0, 650.0)
            smash = (v > 15.0) & (h > 0.3) & (back < 0.7)     # a fast ball off a high one is struck down
            speed = 2.0 * (v - sp.hit_vmin) / (vmax - sp.hit_vmin) - 1.0
        # a lob carries deep only in a narrow band of pace (drag is heavy): about 10 m/s from a metre
        # behind the end line, 12.5 from 3 m, 15 from 4 m (with heavy topspin)
        lob = back > 0.0
        dc = jnp.maximum(-ball[0] - sp.half, 0.0)
        tx = jnp.where(lob, jax.random.uniform(k5, (), minval=0.8, maxval=1.15), tx)
        v = jnp.where(lob, 9.2 + 0.2 * dc + 0.3 * dc ** 2, v)
        w = jnp.where(lob, 500.0, w)
        speed = 2.0 * (v - sp.hit_vmin) / (vmax - sp.hit_vmin) - 1.0
        spin_a = 2.0 * (w - sp.spin_min) / (sp.spin_max - sp.spin_min) - 1.0
    else:
        k3, k4 = jax.random.split(jax.random.fold_in(k1, 11))
        # a short ball (inside the baseline) or a high one is a chance to go for a winner
        chance = (me[0] > -sp.half + 1.0) | (ball[2] > 1.6)
        attack = chance & jax.random.bernoulli(k3, _lv(agg, 0.0, 0.4, 0.8))
        drop = ~attack & jax.random.bernoulli(k4, _lv(tou, 0.0, 0.05, 0.25))
        tx = jnp.where(drop, jax.random.uniform(k1, (), minval=2.5, maxval=4.5),
                       jax.random.uniform(k1, (), minval=7.5, maxval=_lv(mar, 11.2, 10.5, 9.5)))
        y_max = _lv(wid, 1.5, 2.8, 3.6) * _lv(mar, 1.08, 1.0, 0.85) * jnp.where(attack, 1.25, 1.0)
        ty = jax.random.uniform(k2, (), minval=-y_max, maxval=y_max)
        speed = jnp.where(drop, -0.6, _lv(pw, -0.15, 0.15, 0.45) + jnp.where(attack, 0.45, 0.0))
        smash = jnp.array(False)
        if tactic is not None:
            tx = _lv(dep, 2.5, 9.0, 11.3)
            ty = _lv(sid, -3.8, 0.0, 3.8)
            speed = _lv(pac, -0.6, 0.15, 0.75)
            # a short ball has to be soft to land short: slow down toward drop pace below 6.5 m
            speed = speed - (speed + 0.6) * jnp.clip((6.5 - tx) / 4.0, 0.0, 1.0)
    if tt:
        # anywhere on the receiver's court, short or long, with back- or topspin
        k6, k7, k8 = jax.random.split(jax.random.fold_in(k1, 9), 3)
        tx = jnp.where(serving, jax.random.uniform(k6, (), minval=0.5, maxval=1.15), tx)
        ty = jnp.where(serving, jax.random.uniform(k7, (), minval=-0.5, maxval=0.5), ty)
        v_srv = jax.random.uniform(k8, (), minval=6.0, maxval=9.0)
        w_srv = jax.random.uniform(jax.random.fold_in(k8, 1), (), minval=-300.0, maxval=300.0)
        if tactic is not None:
            tx = jnp.where(serving, _lv(dep, 0.5, 0.8, 1.15), tx)
            ty = jnp.where(serving, _lv(sid, -0.5, 0.0, 0.5), ty)
            v_srv, w_srv = _lv(pac, 6.0, 7.5, 9.0), _lv(hgt, -300.0, 0.0, 300.0)
        speed = jnp.where(serving, 2.0 * (v_srv - sp.serve_vmin) / (sp.serve_vmax - sp.serve_vmin) - 1.0, speed)
        spin_a = jnp.where(serving, 2.0 * (w_srv - sp.serve_spin_min) / (sp.serve_spin_max - sp.serve_spin_min) - 1.0,
                           spin_a)
    else:
        srv_ty = st.side * (1.2 if sp.floor_stops else 1.5 if pickle else 2.0)
        srv_tx = 2.6 if sp.floor_stops else 5.0 if pickle else 5.4
        srv_speed = -0.5 if sp.floor_stops else 0.65 if pickle else -0.3
        if tactic is not None:
            # handed returners miss serves much wider than the bot's own (2 m), so a plan goes at most 2.2 m wide
            srv_ty = st.side * _lv(sid, 0.8, 2.0, 2.2)
            srv_speed = _lv(pac, -0.6, -0.3, 0.05)
        tx = jnp.where(serving, srv_tx, tx)
        ty = jnp.where(serving, srv_ty, ty)
        # pickleball serve ~40 mph (18 m/s): 8 + 12 * (a + 1) / 2
        speed = jnp.where(serving, srv_speed, speed)

    # swing only once the ball is already in reach, so the aim uses the true contact point
    to_ball = ball - centre
    dist = jnp.linalg.norm(to_ball)
    entry = centre + to_ball / (dist + 1e-6) * jnp.minimum(dist, 0.9 * radius)
    leaving = jnp.dot(to_ball, bvel) > 0
    in_reach = (dist < 0.75 * radius) | ((dist < radius) & leaving)
    if pickle:
        in_reach = in_reach & ~(in_kitchen & (st.bounces == 0))   # never volley from the kitchen
    if tt:
        in_reach = in_reach & ~before                              # never strike before the bounce
        # a ball it means to smash is let rise to smash height first
        in_reach = in_reach & ~(let_up & (ball[2] - sp.table_z < _lv(agg, 0.6, 0.45, 0.32)) & (bvel[2] > 0))
    # a serve is struck where the toss comes back down to the contact height
    contact = jnp.where(serving, ball.at[2].set(env.serve_height(sp, st.body, i)), jnp.where(in_reach, ball, entry))
    az = jnp.arctan2(ty - contact[1], tx - contact[0])
    a6 = jnp.clip(az / jnp.deg2rad(sp.az_max), -1.0, 1.0)
    a = jnp.zeros(env.ACT_DIM).at[4].set(speed).at[6].set(a6).at[7].set(spin_a if tt else 0.3)
    if tt:
        c = contact * jnp.array([m, m, 1.0])
        a5 = jnp.where(serving, _solve_elevation(sp, c, a, m, tx, True, 0.03, own_first=True),
                       _solve_elevation(sp, c, a, m, tx, False, 0.04 + 0.4 * back, smash))
    else:
        clearance = jnp.where(serving, 0.15, 0.3 if sp.floor_stops else 0.15 if pickle else 0.5) * _lv(mar, 0.4, 1.0, 2.0)
        if tactic is not None:
            clearance = jnp.where(serving, 0.15, _lv(hgt, 0.15, 0.5, 1.5))
        a5 = _solve_elevation(sp, contact * jnp.array([m, m, 1.0]), a, m, tx, serving, clearance,
                              smash & ~serving)

    # jump only for a ball that is nearly over us and just above our reach, not whenever a high ball is
    # on its way (that hopped up and down under every clear)
    top = centre[2] + radius
    jump = (incoming & (ball[2] > top - 0.05) & (ball[2] < top + 0.6)
            & (jnp.linalg.norm(ball[:2] - centre[:2]) < 0.9 * radius))
    return a.at[0].set(des[0]).at[1].set(des[1]).at[2].set(jnp.where(jump, 1.0, -1.0)) \
            .at[3].set(jnp.where(in_reach, 1.0, -1.0)).at[5].set(a5)


def random_action(key):
    return jax.random.uniform(key, (env.ACT_DIM,), minval=-1.0, maxval=1.0)
