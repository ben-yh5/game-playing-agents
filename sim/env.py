"""Two-player racket-sport environment in JAX (single env; vmap for batches).

Agents act at 20 Hz; physics runs at 240 Hz. Each player sees the world rotated
180 degrees about z when it is player 1, so both always "stand" at x<0 facing +x.

Action (8 floats in [-1, 1], in the player's own frame):
  0,1  desired velocity (unit disk -> max speed)
  2    jump if > 0.5 (badminton)
  3    swing if > 0 (hits when the ball is in reach and it is your turn)
  4    shot speed      5 elevation      6 azimuth      7 spin (tennis, pickleball, table tennis)
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

import numpy as np

from . import traits as tr
from .sports import Sport

G = 9.81
DT = 1.0 / 240.0
SUBSTEPS = 12
DECISION_DT = DT * SUBSTEPS
FRAME_EVERY = 4            # render frames at 60 Hz
SERVE_DELAY = 0.3
FAULT_PAUSE = 0.8
ACT_DIM = 8
OBS_DIM = 33
OBS_DIM_TRAITS = OBS_DIM + 5      # + own height, own span, own hand, opponent's height and hand
HAND_OFFSET = 0.2                 # the reach centre sits this share of the reach toward the racket side
BACKHAND = 0.3                    # extra shot difficulty on the backhand side
HIST = 8                          # decision steps of world history kept for reaction delays (0.4 s)
TACTIC_DIM = 5                    # an RL tactics player's plan (see scripted.TACTICS)
SNAP = 20                         # ball pos/vel/spin, both players' pos/vel, landing prediction
TIRE_T = 15.0                     # seconds of rally after which a player is fully tired
PRED_DT = 1.0 / 60.0
PRED_STEPS = 180

# phases
SERVE, RALLY, OVER, PAUSE = 0, 1, 2, 3
# reasons a point ended
R_NONE, R_WINNER, R_OUT, R_NET, R_DOUBLE_FAULT, R_TIMEOUT, R_KITCHEN, R_VOLLEY = 0, 1, 2, 3, 4, 5, 6, 7
REASONS = ["none", "winner", "out", "net", "double_fault", "timeout", "kitchen", "volley"]

M = jnp.array([1.0, -1.0])   # player i's mirror sign


class State(NamedTuple):
    ball_pos: jax.Array
    ball_vel: jax.Array
    ball_spin: jax.Array
    p_pos: jax.Array          # (2, 2)
    p_vel: jax.Array          # (2, 2)
    p_z: jax.Array            # (2,)
    p_vz: jax.Array           # (2,)
    p_swing: jax.Array        # (2,) seconds since last contact
    last_hitter: jax.Array
    bounces: jax.Array        # floor contacts since the last hit
    is_serve: jax.Array
    is_return: jax.Array      # the ball in play is the return of serve
    net_touched: jax.Array
    grounded: jax.Array
    phase: jax.Array
    phase_t: jax.Array
    t: jax.Array
    server: jax.Array
    side: jax.Array           # +1 = server's right (deuce) court, -1 = left
    attempt: jax.Array
    winner: jax.Array         # -1 undecided, 0/1, 2 = no result (timeout)
    reason: jax.Array
    point_idx: jax.Array
    pred: jax.Array           # predicted next floor contact (x, y, seconds from now)
    key: jax.Array
    body: jax.Array           # (2, traits.DIM) height, arm span, hand (+1/-1, 0 none), reaction, misread
    hist: jax.Array           # (HIST, SNAP) what the world looked like, newest first
    misread: jax.Array        # (2, 2) each player's misjudgement of the current shot's landing (unit)
    tactic: jax.Array         # (2, TACTIC_DIM) each tactics player's plan, held between decisions


class Events(NamedTuple):
    hit: jax.Array            # (2,) bool
    serve: jax.Array          # bool
    launch_speed: jax.Array
    bounce: jax.Array         # bool
    net: jax.Array            # ball stopped by the net
    cord: jax.Array           # ball clipped the tape and carried on
    clean_cross: jax.Array    # (2,) ball crossed cleanly after this player's shot
    fault: jax.Array
    let: jax.Array
    point_end: jax.Array


def _gpu():
    return jax.default_backend() == "gpu"


def _where_tree(c, a, b):
    return jax.tree_util.tree_map(lambda x, y: jnp.where(c, x, y), a, b)


def net_height(sp: Sport, y):
    return sp.net_center + (sp.net_post - sp.net_center) * (y / sp.post_y) ** 2


def ball_accel(sp: Sport, vel, spin):
    speed = jnp.linalg.norm(vel)
    a = jnp.array([0.0, 0.0, -G]) - sp.drag_k * speed * vel
    if sp.lift_k > 0:
        # Magnus lift with C_L = r|w| / (2 r|w| + v)  (Cross & Lindsey 2014 fit)
        w = jnp.linalg.norm(spin)
        rw = sp.ball_r * w
        lift = sp.lift_k * sp.ball_r * speed * jnp.cross(spin, vel) / (2.0 * rw + speed + 1e-6)
        a = a + lift
    return a


def floor_bounce(sp: Sport, vel, spin):
    """Impulsive bounce on the court with Coulomb friction (slide or grip)."""
    vz = vel[2]
    jn = (1.0 + sp.e_floor) * (-vz)                      # normal impulse / m
    r_c = jnp.array([0.0, 0.0, -sp.ball_r])              # centre -> contact point
    v_c = vel + jnp.cross(spin, r_c)
    v_t = v_c.at[2].set(0.0)
    vt = jnp.linalg.norm(v_t) + 1e-9
    a = sp.alpha
    jf_mag = jnp.minimum(sp.mu_floor * jn, vt * a / (1.0 + a))
    jf = -jf_mag * v_t / vt                              # friction impulse / m
    new_vel = vel + jf + jnp.array([0.0, 0.0, jn])
    new_spin = spin + jnp.cross(r_c, jf) / (a * sp.ball_r**2)
    return new_vel, new_spin


def fly_to_contact(sp: Sport, pos, vel, spin):
    """Coarse forward sim to the next floor (or table) contact, ignoring net and players.

    Returns (pos, vel) just before the contact, (x, y, t_land) and the net margin."""
    def body(_, c):
        p, v, done, land, t, zm = c
        a = ball_accel(sp, v, spin)
        sp_ = jnp.linalg.norm(v)
        # semi-implicit gravity/Magnus, implicit drag: stable at the coarse step
        v_n = (v + (a + sp.drag_k * sp_ * v) * PRED_DT) / (1.0 + sp.drag_k * sp_ * PRED_DT)
        p_n = p + v_n * PRED_DT
        crossed = (p[0] * p_n[0] < 0) & (zm > 50.0)
        f = p[0] / (p[0] - p_n[0] + 1e-9)
        zc = p[2] + f * (p_n[2] - p[2])
        yc = p[1] + f * (p_n[1] - p[1])
        zm = jnp.where(crossed & ~done, zc - net_height(sp, yc), zm)
        hit_floor = p_n[2] <= sp.ball_r
        if sp.table_z > 0:
            over = (jnp.abs(p_n[0]) <= sp.half) & (jnp.abs(p_n[1]) <= sp.hw)
            hit_floor = hit_floor | (over & (p_n[2] <= sp.table_z + sp.ball_r) & (p[2] >= sp.table_z))
        hit_floor = hit_floor & ~done
        land = jnp.where(hit_floor, jnp.array([p_n[0], p_n[1], t + PRED_DT]), land)
        done = done | hit_floor
        p = jnp.where(done, p, p_n)
        v = jnp.where(done, v, v_n)
        return p, v, done, land, t + PRED_DT, zm

    init = (pos, vel, jnp.array(False), jnp.array([pos[0], pos[1], PRED_STEPS * PRED_DT]),
            jnp.array(0.0), jnp.array(99.0))
    # unrolled on a GPU, where this loop is bound by step-after-step latency, not width
    # (on a CPU unrolling only makes compiling slow)
    p, v, _, land, _, zm = jax.lax.fori_loop(0, PRED_STEPS, body, init, unroll=30 if _gpu() else 1)
    return p, v, land, zm


def predict_landing(sp: Sport, pos, vel, spin):
    """Where the ball next touches the floor (or table).

    Returns (x, y, t_land, z_margin_at_net) where z_margin is ball height minus
    net height when it first crosses x=0 (large if it never does)."""
    _, _, land, zm = fly_to_contact(sp, pos, vel, spin)
    return land[0], land[1], land[2], zm


# ---------------------------------------------------------------------------
# point setup

def reach_centre(sp: Sport, body, p_pos, p_z):
    """(2, 3) centre of each player's hitting zone: scaled by height, shifted to the racket side."""
    off = HAND_OFFSET * sp.reach_r * body[:, 2]
    return jnp.stack([p_pos[:, 0], p_pos[:, 1] - M * off, sp.reach_z * body[:, 0] / tr.H_REF + p_z], axis=1)


def reach_radius(sp: Sport, body):
    return sp.reach_r + tr.ARM_FRAC * (body[:, 1] - tr.H_REF)


def serve_height(sp: Sport, body, server):
    return sp.serve_contact_z * jnp.where(sp.serve_overhead, body[server, 0] / tr.H_REF, 1.0)


def with_bodies(st: State, bodies) -> State:
    return st._replace(body=jnp.asarray(bodies, jnp.float32))


def place_for_serve(sp: Sport, st: State, server, side, attempt) -> State:
    ms, mr = M[server], M[1 - server]
    srv = jnp.array([sp.serve_pos_x, -side * sp.serve_pos_y]) * ms
    rcv = jnp.array([sp.recv_pos_x, -side * sp.recv_pos_y]) * mr
    p_pos = jnp.stack([jnp.where(server == 0, srv, rcv), jnp.where(server == 0, rcv, srv)])
    ball = jnp.array([(sp.serve_pos_x + sp.serve_contact_dx) * ms, -side * sp.serve_pos_y * ms,
                      serve_height(sp, st.body, server) + sp.toss_release])     # in the server's hand
    z2 = jnp.zeros(2)
    return st._replace(
        ball_pos=ball, ball_vel=jnp.zeros(3), ball_spin=jnp.zeros(3),
        p_pos=p_pos, p_vel=jnp.zeros((2, 2)), p_z=z2, p_vz=z2,
        last_hitter=jnp.int32(-1), bounces=jnp.int32(0), is_serve=jnp.array(False),
        is_return=jnp.array(False), net_touched=jnp.array(False), grounded=jnp.array(False),
        phase=jnp.int32(SERVE), phase_t=jnp.float32(0.0),
        server=jnp.int32(server), side=jnp.int32(side), attempt=jnp.int32(attempt),
        winner=jnp.int32(-1), reason=jnp.int32(R_NONE),
        pred=jnp.array([ball[0], ball[1], 0.0]),
    )


def start_point(sp: Sport, st: State, server, side) -> State:
    return place_for_serve(sp, st, server, side, 0)._replace(t=jnp.float32(0.0))


def init_state(sp: Sport, key, server=0, side=1) -> State:
    z = jnp.zeros
    st = State(
        ball_pos=z(3), ball_vel=z(3), ball_spin=z(3), p_pos=z((2, 2)), p_vel=z((2, 2)),
        p_z=z(2), p_vz=z(2), p_swing=jnp.full(2, 9.0), last_hitter=jnp.int32(-1),
        bounces=jnp.int32(0), is_serve=jnp.array(False), is_return=jnp.array(False),
        net_touched=jnp.array(False),
        grounded=jnp.array(False), phase=jnp.int32(SERVE), phase_t=jnp.float32(0.0),
        t=jnp.float32(0.0), server=jnp.int32(server), side=jnp.int32(side),
        attempt=jnp.int32(0), winner=jnp.int32(-1), reason=jnp.int32(R_NONE),
        point_idx=jnp.int32(0), pred=z(3), key=key, body=jnp.asarray(np.stack([tr.DEFAULT] * 2)),
        hist=z((HIST, SNAP)), misread=z((2, 2)), tactic=z((2, TACTIC_DIM)),
    )
    return start_point(sp, st, server, side)


# ---------------------------------------------------------------------------
# shots

def shot(sp: Sport, a, m, contact_z, reach_frac, move_frac, key, serve, noise=True, extra=0.0):
    """Launch velocity and spin (world frame) for a player with mirror sign m."""
    f = lambda x: (jnp.clip(x, -1.0, 1.0) + 1.0) * 0.5
    hz = jnp.clip((contact_z - sp.hit_low_z) / (sp.hit_high_z - sp.hit_low_z), 0.0, 1.0)
    vmax = sp.hit_vmax_low + (sp.hit_vmax_high - sp.hit_vmax_low) * hz
    vmin = jnp.where(serve, sp.serve_vmin, sp.hit_vmin)
    vmax = jnp.where(serve, sp.serve_vmax, vmax)
    emin = jnp.where(serve, sp.serve_elev_min, sp.elev_min)
    emax = jnp.where(serve, sp.serve_elev_max, sp.elev_max)
    smin = jnp.where(serve, sp.serve_spin_min, sp.spin_min)
    smax = jnp.where(serve, sp.serve_spin_max, sp.spin_max)

    sf = f(a[4])
    speed = vmin + (vmax - vmin) * sf
    elev = jnp.deg2rad(emin + (emax - emin) * f(a[5]))
    az = jnp.deg2rad(sp.az_max) * jnp.clip(a[6], -1.0, 1.0)
    spin = smin + (smax - smin) * f(a[7])

    if noise:
        difficulty = reach_frac**2 + 0.5 * move_frac + 0.5 * sf**2 + extra
        sig = jnp.deg2rad(sp.sigma0 + sp.sigma1 * difficulty)
        n = jax.random.normal(key, (3,))
        elev = elev + 0.6 * sig * n[0]       # vertical racket-face error is smaller
        az = az + sig * n[1]
        speed = speed * (1.0 + 0.03 * (1.0 + difficulty) * n[2])

    d = jnp.array([jnp.cos(elev) * jnp.cos(az), jnp.cos(elev) * jnp.sin(az), jnp.sin(elev)])
    vel = speed * d * jnp.array([m, m, 1.0])
    vh = jnp.sqrt(vel[0] ** 2 + vel[1] ** 2) + 1e-9
    axis = jnp.array([-vel[1], vel[0], 0.0]) / vh        # z x v: topspin axis
    w = spin * axis * (1.0 if sp.lift_k > 0 else 0.0)
    return vel, w, speed


# ---------------------------------------------------------------------------
# one physics substep

def substep(sp: Sport, st: State, act, key):
    rally = st.phase == RALLY
    movable = st.phase != SERVE

    # --- players
    des = act[:, 0:2]
    n = jnp.linalg.norm(des, axis=1, keepdims=True)
    # tiring: top speed drops by the player's fatigue share over a long rally
    vmax = sp.p_vmax * (1.0 - st.body[:, 5] * jnp.clip(st.t / TIRE_T, 0.0, 1.0))
    des = des / jnp.maximum(n, 1.0) * (vmax * M)[:, None]
    dv = des - st.p_vel
    dvn = jnp.linalg.norm(dv, axis=1, keepdims=True)
    dv = dv * jnp.minimum(1.0, sp.p_amax * DT / (dvn + 1e-9))
    p_vel = jnp.where(movable, st.p_vel + dv, 0.0)
    p_pos = st.p_pos + p_vel * DT
    own = p_pos[:, 0] * M                               # <0 on own side
    own_c = jnp.clip(own, -(sp.half + sp.x_back), -sp.p_x_min)
    y_c = jnp.clip(p_pos[:, 1], -(sp.hw + sp.y_side), sp.hw + sp.y_side)
    p_vel = p_vel.at[:, 0].set(jnp.where(own_c != own, 0.0, p_vel[:, 0]))
    p_vel = p_vel.at[:, 1].set(jnp.where(y_c != p_pos[:, 1], 0.0, p_vel[:, 1]))
    p_pos = jnp.stack([own_c * M, y_c], axis=1)

    p_vz = st.p_vz
    if sp.jump_v > 0:
        jump = (act[:, 2] > 0.5) & (st.p_z <= 0.0) & movable
        p_vz = jnp.where(jump, sp.jump_v, p_vz)
    p_vz = p_vz - G * DT
    p_z = st.p_z + p_vz * DT
    p_vz = jnp.where(p_z <= 0.0, 0.0, p_vz)
    p_z = jnp.maximum(p_z, 0.0)
    p_swing = st.p_swing + DT

    # --- contacts
    k_hit, k_srv = jax.random.split(key)
    centre = reach_centre(sp, st.body, p_pos, p_z)
    radius = reach_radius(sp, st.body)
    dist = jnp.linalg.norm(st.ball_pos[None, :] - centre, axis=1)
    # serve toss: the ball is held, then released (thrown up or dropped) and struck on its way down
    toss_z = serve_height(sp, st.body, st.server)
    released = (st.phase == SERVE) & (st.phase_t >= SERVE_DELAY)
    just = released & (st.phase_t < SERVE_DELAY + DT)
    v_toss = float(np.sqrt(2 * G * (sp.toss_apex - sp.toss_release))) if sp.toss_apex > sp.toss_release else 0.0
    ball_vel0 = jnp.where(just, jnp.array([0.0, 0.0, v_toss]), st.ball_vel)
    ball_side = jnp.where(st.ball_pos[0] < 0, 0, 1)
    if sp.floor_stops:
        bounce_ok = jnp.array(True)
    elif sp.table_z > 0:
        # a stroke before the ball has bounced on the striker's court is allowed here and
        # judged below (obstruction); the serve bounces on both courts first
        bounce_ok = st.bounces <= jnp.where(st.is_serve, 2, 1)
    else:
        must_bounce = (st.is_serve | st.is_return) if sp.two_bounce else st.is_serve
        bounce_ok = jnp.where(must_bounce, st.bounces == 1, st.bounces <= 1)
    idx = jnp.arange(2)
    can = (rally & (st.last_hitter != idx) & (ball_side == idx) & ~st.grounded & bounce_ok
           & (act[:, 3] > 0) & (dist < radius))
    any_hit = can.any()
    hitter = jnp.argmax(can)
    move_frac = jnp.linalg.norm(p_vel[hitter]) / sp.p_vmax
    # a ball on the side away from the racket hand is a backhand: a little less accurate
    forehand_side = (st.ball_pos[1] - p_pos[hitter, 1]) * (-M[hitter] * st.body[hitter, 2])
    backhand = (st.body[hitter, 2] != 0) & (forehand_side < -0.1)
    h_vel, h_spin, h_speed = shot(sp, act[hitter], M[hitter], st.ball_pos[2],
                                  dist[hitter] / radius[hitter], move_frac, k_hit, False,
                                  extra=jnp.where(backhand, BACKHAND, 0.0))

    do_serve = released & ~just & (st.ball_pos[2] <= toss_z) & (ball_vel0[2] <= 0)
    s_vel, s_spin, s_speed = shot(sp, act[st.server], M[st.server], st.ball_pos[2],
                                  0.0, 0.0, k_srv, True)

    contact = any_hit | do_serve
    who = jnp.where(do_serve, st.server, hitter)
    ball_vel = jnp.where(do_serve, s_vel, jnp.where(any_hit, h_vel, ball_vel0))
    ball_spin = jnp.where(do_serve, s_spin, jnp.where(any_hit, h_spin, st.ball_spin))
    last_hitter = jnp.where(contact, who, st.last_hitter)
    bounces = jnp.where(contact, 0, st.bounces)
    is_serve = jnp.where(do_serve, True, jnp.where(any_hit, False, st.is_serve))
    is_return = jnp.where(do_serve, False, jnp.where(any_hit, st.is_serve, st.is_return))
    net_touched = jnp.where(contact, False, st.net_touched)
    p_swing = jnp.where(contact & (idx == who), 0.0, p_swing)
    phase = jnp.where(do_serve, RALLY, st.phase)
    phase_t = jnp.where(do_serve, 0.0, st.phase_t)
    hit_ev = contact & (idx == who)

    # --- ball flight
    flying = ((phase != SERVE) | released) & ~st.grounded
    acc = ball_accel(sp, ball_vel, ball_spin)
    v_n = ball_vel + acc * DT
    p_n = st.ball_pos + v_n * DT
    ball_vel = jnp.where(flying, v_n, ball_vel)
    ball_pos = jnp.where(flying, p_n, st.ball_pos)

    # --- net
    px = st.ball_pos[0]
    crossing = flying & (px * ball_pos[0] < 0)
    fr = px / (px - ball_pos[0] + 1e-12)
    yc = st.ball_pos[1] + fr * (ball_pos[1] - st.ball_pos[1])
    zc = st.ball_pos[2] + fr * (ball_pos[2] - st.ball_pos[2])
    margin = zc - net_height(sp, yc)
    in_net_span = jnp.abs(yc) <= sp.post_y
    if sp.table_z > 0:
        in_net_span = in_net_span & (zc > sp.table_z)      # the net stands on the table
    into_net = crossing & in_net_span & (margin <= -sp.ball_r)
    cord = crossing & in_net_span & (margin > -sp.ball_r) & (margin <= sp.ball_r)
    clean = crossing & ~into_net & ~cord
    # stopped by the net: drop back on the hitter's side
    ball_pos = jnp.where(into_net, ball_pos.at[0].set(-jnp.sign(ball_vel[0]) * 0.05), ball_pos)
    ball_vel = jnp.where(into_net, jnp.array([-0.1 * ball_vel[0], 0.3 * ball_vel[1],
                                              jnp.minimum(ball_vel[2], 0.0)]), ball_vel)
    ball_vel = jnp.where(cord, jnp.array([0.35 * ball_vel[0], ball_vel[1],
                                          0.4 * jnp.abs(ball_vel[2]) + 0.5]), ball_vel)
    net_touched = net_touched | cord

    # --- floor
    floor = flying & (ball_pos[2] <= sp.ball_r) & (ball_vel[2] < 0)
    ball_pos = jnp.where(floor, ball_pos.at[2].set(sp.ball_r), ball_pos)
    if sp.table_z > 0:
        # table top: only a ball coming down onto it from above bounces there
        over = (jnp.abs(ball_pos[0]) <= sp.half) & (jnp.abs(ball_pos[1]) <= sp.hw)
        table = (flying & over & (ball_pos[2] <= sp.table_z + sp.ball_r) & (st.ball_pos[2] >= sp.table_z)
                 & (ball_vel[2] < 0))
        ball_pos = jnp.where(table, ball_pos.at[2].set(sp.table_z + sp.ball_r), ball_pos)
        contact_ = floor | table
        b_vel, b_spin = floor_bounce(sp, ball_vel, ball_spin)
        ball_vel = jnp.where(contact_, b_vel, ball_vel)
        ball_spin = jnp.where(contact_, b_spin, ball_spin)
        tiny = contact_ & (jnp.abs(ball_vel[2]) < 0.3)
        ball_vel = jnp.where(tiny, ball_vel.at[2].set(0.0), ball_vel)
        grounded = st.grounded | (tiny & (jnp.linalg.norm(ball_vel) < 0.2))
    elif sp.floor_stops:
        ball_vel = jnp.where(floor, jnp.zeros(3), ball_vel)
        grounded = st.grounded | floor
    else:
        b_vel, b_spin = floor_bounce(sp, ball_vel, ball_spin)
        ball_vel = jnp.where(floor, b_vel, ball_vel)
        ball_spin = jnp.where(floor, b_spin, ball_spin)
        # let a dead ball come to rest
        tiny = floor & (jnp.abs(ball_vel[2]) < 0.3)
        ball_vel = jnp.where(tiny, ball_vel.at[2].set(0.0), ball_vel)
        grounded = st.grounded | (tiny & (jnp.linalg.norm(ball_vel) < 0.2))

    # --- rules
    s = jnp.where(ball_pos[0] > 0, 1, 0)                 # side the ball touched
    in_court = (jnp.abs(ball_pos[0]) <= sp.half) & (jnp.abs(ball_pos[1]) <= sp.hw)
    tsign = (st.side * M[st.server]).astype(jnp.float32)
    in_box = ((s != st.server) & (jnp.abs(ball_pos[0]) >= sp.serve_near)
              & (jnp.abs(ball_pos[0]) <= sp.serve_far) & (ball_pos[1] * tsign >= 0)
              & (jnp.abs(ball_pos[1]) <= sp.hw))
    hitter_ = last_hitter
    winner = jnp.int32(-1)
    reason = jnp.int32(R_NONE)
    fault = jnp.array(False)
    let = jnp.array(False)

    ev = floor & rally
    if sp.floor_stops:
        # badminton: first floor contact always decides the rally
        srv_in = is_serve & in_box
        crossed_ok = (s != hitter_) & in_court & ~is_serve
        hitter_wins = srv_in | crossed_ok
        loser = jnp.where(hitter_wins, 1 - hitter_, hitter_)
        reason_f = jnp.where(hitter_wins, R_WINNER, jnp.where(s == hitter_, R_NET, R_OUT))
        winner = jnp.where(ev, 1 - loser, winner)
        reason = jnp.where(ev, reason_f, reason)
        new_bounces = bounces + floor.astype(jnp.int32)
    elif sp.table_z > 0:
        # table tennis: bounces count table touches. The serve touches the server's court and
        # then the receiver's (Law 2.6.3); a return touches the opponent's court directly (2.7.1)
        own_side = s == hitter_
        need = jnp.where(is_serve, 2, 1)
        srv_fault = is_serve & jnp.where(bounces == 0, ~own_side, (bounces == 1) & own_side)
        srv_let = is_serve & (bounces == 1) & ~own_side & net_touched & sp.serve_lets
        lose_first = ~is_serve & (bounces == 0) & own_side
        done_ = bounces == need                              # the receiver let it bounce again
        # touching the floor: a fault or out before the ball has reached the opponent's court,
        # a winner after it (2.10.1.3)
        short = bounces < need
        srv_fault = (table & srv_fault) | (floor & is_serve & short)
        dbl = srv_fault & (st.attempt + 1 >= sp.max_serves)
        lose = (table & lose_first) | (floor & ~is_serve & short)
        win = (table & done_) | (floor & ~short)
        w = jnp.where(lose, 1 - hitter_, jnp.where(dbl, 1 - st.server, jnp.where(win, hitter_, -1)))
        r = jnp.where(lose, jnp.where(table, R_NET, R_OUT),
                      jnp.where(dbl, R_DOUBLE_FAULT, jnp.where(win, R_WINNER, R_NONE)))
        ev = contact_ & rally
        winner = jnp.where(ev, w, winner)
        reason = jnp.where(ev, r, reason)
        fault = ev & srv_fault & ~dbl
        let = ev & table & srv_let
        new_bounces = bounces + table.astype(jnp.int32)
    else:
        first = bounces == 0
        own_side = s == hitter_
        legal = jnp.where(is_serve, in_box, in_court)
        # first bounce
        lose_first = first & (own_side | ~legal) & ~is_serve
        srv_fault = first & is_serve & (own_side | ~in_box)
        srv_let = first & is_serve & in_box & net_touched & sp.serve_lets
        dbl = srv_fault & (st.attempt + 1 >= sp.max_serves)
        second = bounces == 1
        w_first = jnp.where(lose_first, 1 - hitter_, -1)
        w_dbl = jnp.where(dbl, 1 - st.server, -1)
        w_second = jnp.where(second, 1 - s, -1)
        w = jnp.maximum(jnp.maximum(w_first, w_dbl), w_second)
        r = jnp.where(lose_first, jnp.where(own_side, R_NET, R_OUT),
                      jnp.where(dbl, R_DOUBLE_FAULT, jnp.where(second, R_WINNER, R_NONE)))
        winner = jnp.where(ev, w, winner)
        reason = jnp.where(ev, r, reason)
        fault = ev & srv_fault & ~dbl
        let = ev & srv_let
        new_bounces = bounces + floor.astype(jnp.int32)

    net_end = into_net & rally
    winner = jnp.where(net_end, 1 - hitter_, winner)
    reason = jnp.where(net_end, R_NET, reason)
    if sp.kitchen > 0:
        # volleying with the feet in the non-volley zone loses the point at once
        volley = any_hit & (st.bounces == 0)
        in_kitchen = jnp.abs(p_pos[hitter, 0]) <= sp.kitchen
        k_fault = volley & in_kitchen
        winner = jnp.where(k_fault, 1 - hitter, winner)
        reason = jnp.where(k_fault, R_KITCHEN, reason)
    if sp.table_z > 0:
        # striking the ball before it has touched your court is obstruction (Law 2.5.8), unless
        # it had already passed beyond your end line without touching it (2.10.1.4)
        volley = any_hit & (st.bounces < jnp.where(st.is_serve, 2, 1))
        past_end = jnp.abs(st.ball_pos[0]) > sp.half
        winner = jnp.where(volley, jnp.where(past_end, hitter, 1 - hitter), winner)
        reason = jnp.where(volley, jnp.where(past_end, R_OUT, R_VOLLEY), reason)
    t = st.t + DT
    timeout = rally & (t > sp.point_time_max) & (winner < 0)
    winner = jnp.where(timeout, 2, winner)
    reason = jnp.where(timeout, R_TIMEOUT, reason)
    ended = winner >= 0

    phase = jnp.where(ended, OVER, jnp.where(fault | let, PAUSE, phase))
    phase_t = jnp.where(ended | fault | let, 0.0, phase_t) + DT
    attempt = jnp.where(fault, st.attempt + 1, st.attempt)

    new = st._replace(
        ball_pos=ball_pos, ball_vel=ball_vel, ball_spin=ball_spin,
        p_pos=p_pos, p_vel=p_vel, p_z=p_z, p_vz=p_vz, p_swing=p_swing,
        last_hitter=last_hitter, bounces=new_bounces, is_serve=is_serve, is_return=is_return,
        net_touched=net_touched, grounded=grounded, phase=phase, phase_t=phase_t, t=t,
        attempt=attempt, winner=jnp.where(ended, winner, st.winner),
        reason=jnp.where(ended, reason, st.reason),
    )
    # after a fault/let pause, set up the next serve
    resume = (new.phase == PAUSE) & (new.phase_t >= FAULT_PAUSE)
    new = _where_tree(resume, place_for_serve(sp, new, st.server, st.side, attempt)._replace(t=t), new)

    events = Events(
        hit=hit_ev, serve=do_serve,
        launch_speed=jnp.where(do_serve, s_speed, jnp.where(any_hit, h_speed, 0.0)),
        bounce=contact_ if sp.table_z > 0 else floor, net=into_net, cord=cord,
        clean_cross=clean & rally & (idx == hitter_) & (ball_pos[0] * M[jnp.clip(hitter_, 0, 1)] > 0),
        fault=fault, let=let, point_end=ended & (st.winner < 0),
    )
    return new, events


# ---------------------------------------------------------------------------
# decision step

def _update_pred(sp: Sport, st: State) -> State:
    x, y, tl, _ = predict_landing(sp, st.ball_pos, st.ball_vel, st.ball_spin)
    held = (st.phase == SERVE) | st.grounded
    pred = jnp.where(held, jnp.array([st.ball_pos[0], st.ball_pos[1], 0.0]), jnp.array([x, y, tl]))
    st = st._replace(pred=pred)
    # a freshly set-up point: everyone's memory of the world starts as the current scene
    new = (st.phase == SERVE) & (st.phase_t == 0.0)
    return st._replace(hist=jnp.where(new, jnp.tile(snapshot(st), (HIST, 1)), st.hist))


# ---------------------------------------------------------------------------
# perception: people track a flying ball well, but react late to a new shot. For `reaction`
# seconds after the opponent strikes the ball, a player still sees the old trajectory carried
# on; after that it sees the real ball. Its read of the landing spot is off by `misread`
# metres per second of flight still to go, so the read sharpens as the ball comes in.

def snapshot(st: State):
    return jnp.concatenate([st.ball_pos, st.ball_vel, st.ball_spin, st.p_pos.ravel(), st.p_vel.ravel(), st.pred])


def perceive(st: State, i):
    """What player i sees now (world frame): ball pos/vel/spin, players' pos/vel, landing read."""
    now = snapshot(st)
    since = st.p_swing[1 - i]                       # time since the opponent last struck the ball
    late = since < st.body[i, 3]
    k = jnp.clip(jnp.floor(since / DECISION_DT).astype(jnp.int32) + 1, 0, HIST - 1)
    before = st.hist[k]                             # the scene just before that stroke
    dt = since + DECISION_DT
    g = jnp.array([0.0, 0.0, -G])
    old_ball = before[0:3] + before[3:6] * dt + 0.5 * g * dt**2
    old_vel = before[3:6] + g * dt
    seen = jnp.where(late, now.at[0:3].set(old_ball).at[3:6].set(old_vel).at[17:20].set(before[17:20]), now)
    ball, vel, spin = seen[0:3], seen[3:6], seen[6:9]
    p_pos, p_vel, pred = seen[9:13].reshape(2, 2), seen[13:17].reshape(2, 2), seen[17:20]
    left = jnp.clip(pred[2], 0.0, 2.0)
    pred = pred.at[:2].add(st.misread[i] * st.body[i, 4] * left)
    return ball, vel, spin, p_pos, p_vel, pred


def step(sp: Sport, st: State, act, collect_frames: bool = False):
    """Advance one decision step (SUBSTEPS physics steps).

    Returns (state, events summed/any-ed over the substeps, frames or None)."""
    act = jnp.clip(act, -1.0, 1.0)
    key, sub = jax.random.split(st.key)
    st = st._replace(key=key)

    def body(s, i):
        s, ev = substep(sp, s, act, jax.random.fold_in(sub, i))
        frame = ((s.ball_pos, s.ball_vel, s.ball_spin, s.p_pos, s.p_vel, s.p_z, s.p_swing, s.phase)
                 if collect_frames else None)
        return s, (ev, frame)

    st, (evs, frames) = jax.lax.scan(body, st, jnp.arange(SUBSTEPS), unroll=SUBSTEPS if _gpu() else 1)
    agg = Events(
        hit=evs.hit.any(0), serve=evs.serve.any(), launch_speed=evs.launch_speed.max(),
        bounce=evs.bounce.any(), net=evs.net.any(), cord=evs.cord.any(),
        clean_cross=evs.clean_cross.any(0), fault=evs.fault.any(), let=evs.let.any(),
        point_end=evs.point_end.any(),
    )
    st = _update_pred(sp, st)
    # remember the scene; a new shot gets a fresh misjudgement from each player
    k_read = jax.random.fold_in(sub, SUBSTEPS)
    shot_now = agg.hit.any() | agg.serve
    st = st._replace(hist=jnp.concatenate([snapshot(st)[None], st.hist[:-1]]),
                     misread=jnp.where(shot_now, jax.random.normal(k_read, (2, 2)), st.misread))
    return st, agg, (frames, evs) if collect_frames else None


def rewards(st: State, ev: Events):
    """Zero-sum point reward (+1/-1) for each player, given at the point's end."""
    w = st.winner
    r0 = jnp.where(w == 0, 1.0, jnp.where(w == 1, -1.0, 0.0))
    r = jnp.array([r0, -r0])
    return jnp.where(ev.point_end, r, 0.0)


def next_point(sp: Sport, st: State) -> State:
    """Training schedule: alternate server every point, side every two points."""
    i = st.point_idx + 1
    server = i % 2
    side = jnp.where((i // 2) % 2 == 0, 1, -1)
    return _update_pred(sp, start_point(sp, st._replace(point_idx=i), server, side))


# ---------------------------------------------------------------------------
# observations

def observe(sp: Sport, st: State, traits: bool = False):
    """(2, OBS_DIM) observations, each in that player's own rotated frame.

    With traits, also each player's own body and the opponent's height and hand
    (OBS_DIM_TRAITS), and the ball relative to the player's real hitting zone."""
    L = sp.half
    out = []
    for i in (0, 1):
        m = M[i]
        if traits:      # the world as this player perceives it; its own body it knows now
            ball, vel, spin, pp, pv, pred = perceive(st, i)
        else:
            ball, vel, spin, pp, pv, pred = st.ball_pos, st.ball_vel, st.ball_spin, st.p_pos, st.p_vel, st.pred
        me, op = st.p_pos[i] * m, pp[1 - i] * m
        mv, ov = st.p_vel[i] * m, pv[1 - i] * m
        b = ball * jnp.array([m, m, 1.0])
        bv = vel * jnp.array([m, m, 1.0])
        bs = spin * jnp.array([m, m, 1.0])
        pr = pred[:2] * m
        elig = (st.phase == RALLY) & (st.last_hitter != i) & ~st.grounded
        # must bounce before it may be hit (the serve; also the return under the two-bounce rule)
        must = (st.is_serve | st.is_return) if sp.two_bounce else st.is_serve
        if traits:
            c = reach_centre(sp, st.body, st.p_pos, st.p_z)[i] * jnp.array([m, m, 1.0])
            rel = b - c
        else:
            rel = b - jnp.array([me[0], me[1], sp.reach_z + st.p_z[i]])
        out.append(jnp.concatenate([
            me / L, mv / sp.p_vmax, st.p_z[i:i + 1],
            op / L, ov / sp.p_vmax,
            b / jnp.array([L, L, 5.0]), bv / 30.0, bs / 300.0,
            pr / L, jnp.minimum(pred[2:3], 3.0) / 3.0,
            jnp.stack([
                elig.astype(jnp.float32), st.bounces.astype(jnp.float32), must.astype(jnp.float32),
                (st.server == i).astype(jnp.float32), (st.phase == SERVE).astype(jnp.float32),
                st.side.astype(jnp.float32), st.attempt.astype(jnp.float32),
                (b[0] < 0).astype(jnp.float32), (st.phase == OVER).astype(jnp.float32),
            ]),
            rel / L,
            *([jnp.stack([(st.body[i, 0] - tr.H_REF) / 0.1, (st.body[i, 1] - tr.H_REF) / 0.1, st.body[i, 2],
                          (st.body[1 - i, 0] - tr.H_REF) / 0.1, st.body[1 - i, 2]])] if traits else []),
        ]))
    return jnp.stack(out)
