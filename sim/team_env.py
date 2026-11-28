"""Team-sport environment in JAX (single env; vmap for batches): soccer, beach volleyball and
3x3 basketball.

N players per side (static, from the sport constants). Players 0..N-1 are team 0 (defends
x<0, attacks +x), N..2N-1 team 1. Same conventions as sim/env.py: physics at 240 Hz,
decisions at 20 Hz, and team 1 sees the world rotated 180 degrees about z, so every team
attacks +x in its own frame. In 3v3 soccer, player 0 of each team is the goalkeeper.

Action (8 floats in [-1, 1] per player, in the team's own frame):
  0,1  desired velocity (unit disk -> max speed)
  2    soccer: tackle (lunge) if > 0.5      volleyball: jump if > 0.5
  3    touch if > 0: kick / head / keeper catch and release; volleyball contact
  4    launch speed      5 elevation (loft)      6,7 direction (any length; zero = +x)
The serve (volleyball) is tossed: the ball leaves the server's hand TOSS_T after the restart,
TOSS_BELOW under the contact height, and is struck with the server's 4..7 when it comes back
down to the server's hand. The server's 3 at the toss picks it: <= 0 a float-serve toss
(peaks FLOAT_APEX over the contact height: struck about SERVE_DELAY after the restart), > 0 a
jump-serve toss (higher, JUMP_APEX, and drifting forward). Jumping before contact makes a jump
serve: the hand meets the ball higher and the serve can be faster.

Basketball has one basket (at +x) that both teams attack, so there is no mirroring: every
team's frame is the world frame, and who has the ball is in the observation instead. Its
action:
  0,1  desired velocity      2  jump if > 0.5
  3    with the ball: > 0.5 shoot, (0, 0.5] pass, [-0.5, 0] dribble, < -0.5 hold (pick it up);
       without it: > 0 steal (an opponent's ball in reach) or block (a rising shot in reach)
  4    launch speed      5 elevation (arc)
  6,7  pass direction; a shot is aimed at the rim, 6 turns it by up to 0.1 rad
A free ball in a player's hands reach is caught automatically (passes, rebounds, loose balls).

Bodies (State.body, (2N, traits.DIM): height, arm span, hand, ..., fatigue; see sim/traits.py). The sport constants
are for the default body, which plays exactly as without bodies. Height scales every reach
and contact height (soccer: the head, the keeper's hands, the ball/body contact; volleyball:
the reach sphere, block and serve contact; basketball: the release and hold height, the
block, catch and steal heights); arm span adds ARM_FRAC x (span - H_REF) to every reach
radius (kick, catch, volleyball contact, block width, steal, block). Jumping is the same for
everyone. The hand (+1 right, -1 left, 0 none) picks the strong side: the kicking foot
(soccer: a low ball on the weak-foot side of the kick direction), the hitting arm (volleyball:
a jumping hit on the other side; the serve is tossed in front of the hitting shoulder) and the
dribbling hand (basketball; a pass across to the weak side). A weak-side contact adds WEAK
to the touch difficulty, like a racket backhand. Fatigue: play is continuous, so each player
has a tiredness (State.p_tired, 0..1) that builds while running faster than REST_U of top speed
(full in TIRE_UP seconds of flat-out sprinting) and wears off while slower (TIRE_DOWN seconds
standing); top speed drops by fatigue x tiredness.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import env, traits as tr
from .team_sports import TeamSport

G, DT, SUBSTEPS, DECISION_DT, FRAME_EVERY = env.G, env.DT, env.SUBSTEPS, env.DECISION_DT, env.FRAME_EVERY
M = env.M
ACT_DIM = 8
N_GAME = 10
KICKOFF_DELAY = 0.6
SERVE_DELAY = 1.0       # volleyball: a standing float serve is struck about this long after the restart
TOSS_T = 0.04           # the toss leaves the hand (not on a substep boundary)
TOSS_BELOW = 0.8        # ... this far below the contact height, rising to
FLOAT_APEX = 0.9        # ... this far over it (float toss) or
JUMP_APEX = 2.0         # ... this far (jump toss), which also drifts forward at
JUMP_FWD = 0.4          # ... this speed (m/s)
V_FLOAT = float(np.sqrt(2 * G * (TOSS_BELOW + FLOAT_APEX)))
V_JUMP = float(np.sqrt(2 * G * (TOSS_BELOW + JUMP_APEX)))
TACKLE_LUNGE = 0.2      # a tackle reaches the ball only during the first part of it
HOLD_MIN = 0.6          # a keeper holds the ball at least this long ...
HOLD_MAX = 4.0          # ... and at most this long (futsal's 4 seconds), then drops it
ROLL_VZ = 0.6           # a floor contact slower than this (after the bounce) rolls
TACKLE_VMAX = 10.0
SHIELD_T = 0.6          # a ball the last toucher played this recently and still has in reach ...
STEAL_KICK = 0.3        # ... is won by an opponent's kick only with this chance per attempt,
STEAL_TACKLE = 0.6      # ... or by a tackle with this one; a failed attempt waits touch_cool
JUMP_CARRY = 0.35       # share of the run-up speed kept at take-off (the rest goes into height)
BLOCK_P = 0.5           # basketball: a block attempt with the ball in reach gets a hand on it
PRED_DT = 0.05
PRED_STEPS = 60
WEAK = 0.3              # extra touch difficulty on the weak side (foot, hitting arm, hand)
TOSS_SIDE = 0.2         # volleyball: the serve is held/tossed this far toward the hitting shoulder
REST_U = 0.5            # fatigue: running above this share of top speed tires, below it recovers
TIRE_UP = 15.0          # ... seconds of flat-out sprinting from fresh to fully tired
TIRE_DOWN = 20.0        # ... seconds standing from fully tired to fresh
OBS_TRAITS = True       # observe(traits=True): + own body, teammates' and opponents' heights

# phases: SET = kick-off or serve about to happen, PLAY, OVER = point/goal/half decided
SET, PLAY, OVER = 0, 1, 2
(R_NONE, R_GOAL, R_HALF, R_FULL, R_WINNER, R_DROPPED, R_OUT, R_FOUR, R_DOUBLE, R_NET_TOUCH,
 R_ANTENNA, R_TIMEOUT, R_ONE, R_TWO, R_SHOT_CLOCK, R_NOT_CLEARED) = range(16)
REASONS = ["none", "goal", "half_time", "full_time", "winner", "dropped", "out", "four_hits",
           "double_hit", "net_touch", "antenna", "timeout", "one_point", "two_points", "shot_clock",
           "not_cleared"]
# basketball
CHECK_X = -3.6          # check ball spot, just behind the top of the arc


class State(NamedTuple):
    ball_pos: jax.Array
    ball_vel: jax.Array
    p_pos: jax.Array          # (P, 2)
    p_vel: jax.Array          # (P, 2)
    p_z: jax.Array            # (P,)
    p_vz: jax.Array
    p_touch: jax.Array        # (P,) seconds since this player's last touch
    p_recover: jax.Array      # (P,) tackle time left (soccer)
    holder: jax.Array         # keeper holding the ball, -1 = none
    hold_t: jax.Array
    last_touch: jax.Array     # player, -1 = none since the kick-off / serve
    touches: jax.Array        # consecutive touches by last_touch's team (volleyball)
    block_last: jax.Array     # the last touch was a block
    is_serve: jax.Array       # the ball in play is the serve
    phase: jax.Array
    phase_t: jax.Array
    t: jax.Array              # time since the kick-off / serve
    clock: jax.Array          # match clock, runs only while the ball is in play (soccer)
    half: jax.Array
    kick_team: jax.Array      # team kicking off / serving
    first_kick: jax.Array     # team that kicked off the first half
    server: jax.Array         # serving player (volleyball)
    srv_last: jax.Array       # (2,) index within the team of who served last, -1 = nobody yet
    goals: jax.Array          # (2,)
    winner: jax.Array         # -1 undecided, 0/1, 2 = no result (half over, timeout)
    reason: jax.Array
    point_idx: jax.Array
    pred: jax.Array           # volleyball, basketball: next floor contact (x, y, s); soccer: ball in 1 s
    key: jax.Array
    # basketball (holder is the ball handler, p_recover the steal/block attempt cool-down)
    shot_clock: jax.Array
    poss: jax.Array           # team in control of the ball (it keeps it while a shot or pass flies)
    clear: jax.Array          # poss must take the ball behind the arc before it can score
    shot_live: jax.Array      # the free ball is a shot that hasn't touched anything yet
    shot_val: jax.Array       # 1 or 2: the last shot's value (0 = no shot since the last control)
    rim_hit: jax.Array        # the rim was touched since the last control: the shot clock is off
    bb_hold: jax.Array        # the holder holds the ball (False: dribbling)
    ot_base: jax.Array        # (2,) score when overtime began
    body: jax.Array           # (P, traits.DIM) height, arm span, hand (+1 right, -1 left, 0 none), ..., fatigue
    p_tired: jax.Array        # (P,) tiredness 0..1: top speed drops by fatigue x tiredness


class Events(NamedTuple):
    touch: jax.Array          # (P,) any contact: kick, tackle, catch, release, volleyball contact, block
    tackle: jax.Array         # (P,) tackle started
    block: jax.Array          # (P,)
    catch: jax.Array          # (P,)
    serve: jax.Array          # kick-off taken or serve struck
    launch_speed: jax.Array
    bounce: jax.Array         # floor contact that bounced (not rolling)
    wall: jax.Array
    post: jax.Array
    net: jax.Array            # ball hit the net (volleyball)
    goal: jax.Array
    point_end: jax.Array
    shot: jax.Array           # (P,) basketball: released a shot
    steal: jax.Array          # (P,) basketball: took the ball off a dribbler / holder


def n_players(sp: TeamSport):
    return 2 * sp.n


def teams(sp: TeamSport):
    return jnp.arange(n_players(sp)) // sp.n


def keeper_mask(sp: TeamSport):
    return jnp.array([sp.keeper and i % sp.n == 0 for i in range(n_players(sp))])


def mirror(sp: TeamSport):
    """Per-team mirror sign: every team attacks +x in its own frame (basketball: one basket)."""
    return jnp.ones(2) if sp.kind == "basketball" else M


def inside_arc(sp: TeamSport, xy):
    """Inside the 2-point line: the arc round the rim, and its straight parts near the end line."""
    dx0 = (sp.arc_r**2 - sp.arc_y**2) ** 0.5           # where the arc meets the straight parts
    d = jnp.linalg.norm(xy - jnp.array([sp.basket_x, 0.0]), axis=-1)
    return (jnp.abs(xy[..., 1]) < sp.arc_y) & ((xy[..., 0] > sp.basket_x - dx0) | (d < sp.arc_r))


def point_value(sp: TeamSport, st: State):
    """Points the decided point/goal is worth (basketball: 2 from behind the arc)."""
    return jnp.where(st.reason == R_TWO, 2, 1)


def obs_dim(sp: TeamSport, traits: bool = False):
    return 9 + 12 + 6 * (n_players(sp) - 1) + N_GAME + ((3 + n_players(sp) - 1) if traits else 0)


def scale(body):
    """(P,) height relative to the reference body: every reach/contact height scales with it."""
    return body[:, 0] / tr.H_REF


def arm(body):
    """(P,) extra reach radius from a longer arm span (0 for the default body)."""
    return tr.ARM_FRAC * (body[:, 1] - tr.H_REF)


def with_bodies(sp: TeamSport, st: State, bodies) -> State:
    """Give the players bodies ((2N, traits.DIM): team 0's players then team 1's), at a restart: a ball
    waiting in a server's or handler's hands moves to where that body holds it."""
    st = st._replace(body=jnp.asarray(bodies, jnp.float32))
    if sp.kind == "volleyball":
        st = st._replace(ball_pos=_serve_spot(sp, st, st.server))
    if sp.kind == "basketball":
        h = jnp.clip(st.holder, 0)
        spot = _bb_hold_spot(sp, st.p_pos[h], jnp.array([sp.basket_x, 0.0]) - st.p_pos[h], st.p_z[h], scale(st.body)[h])
        st = st._replace(ball_pos=jnp.where(st.holder >= 0, spot, st.ball_pos))
    return _update_pred(sp, st)


# ---------------------------------------------------------------------------
# ball

def launch(sp: TeamSport, a, m, vmin, vmax, emin, emax, difficulty, key, noise=True):
    """Launch velocity (world frame) from a player's action, for a team with mirror sign m."""
    f = lambda x: (jnp.clip(x, -1.0, 1.0) + 1.0) * 0.5
    sf = f(a[4])
    speed = vmin + (vmax - vmin) * sf
    elev = jnp.deg2rad(emin + (emax - emin) * f(a[5]))
    az = jnp.arctan2(a[7], a[6])
    if noise:
        sig = jnp.deg2rad(sp.sigma0 + sp.sigma1 * (difficulty + 0.5 * sf**2))
        n = jax.random.normal(key, (3,))
        elev = elev + 0.6 * sig * n[0]
        az = az + sig * n[1]
        speed = speed * (1.0 + 0.03 * (1.0 + difficulty) * n[2])
    d = jnp.array([jnp.cos(elev) * jnp.cos(az), jnp.cos(elev) * jnp.sin(az), jnp.sin(elev)])
    return speed * d * jnp.array([m, m, 1.0]), speed


def touch_range(sp: TeamSport, contact_z, airborne):
    """(vmin, vmax, elev_min, elev_max) for a field touch at this height."""
    hz = jnp.clip((contact_z - sp.touch_low_z) / (sp.touch_high_z - sp.touch_low_z), 0.0, 1.0)
    if sp.kind == "volleyball":
        hz = hz * jnp.where(airborne, 1.0, sp.standing_frac)      # a hard spike needs a jump
    vmax = sp.touch_vmax_low + (sp.touch_vmax_high - sp.touch_vmax_low) * hz
    return sp.touch_vmin, vmax, sp.elev_min, sp.elev_max


def _floor(sp: TeamSport, pos, vel, active):
    """Floor contact: bounce, or roll (with rolling resistance) when the bounce would be tiny."""
    floor = active & (pos[2] <= sp.ball_r) & (vel[2] < 0)
    pos = jnp.where(floor, pos.at[2].set(sp.ball_r), pos)
    roll = floor & (-vel[2] * sp.e_floor < ROLL_VZ)
    b_vel, _ = env.floor_bounce(sp, vel, jnp.zeros(3))
    vel = jnp.where(roll, vel.at[2].set(0.0), jnp.where(floor, b_vel, vel))
    if sp.roll_k > 0:
        vh = jnp.linalg.norm(vel[:2])
        k = jnp.where(roll, jnp.maximum(vh - sp.roll_k * G * DT, 0.0) / (vh + 1e-9), 1.0)
        vel = vel * jnp.array([k, k, 1.0])
    return pos, vel, floor, floor & ~roll


def _posts(sp: TeamSport, pos, vel):
    """Bounce off the goal posts and crossbars (capsules around their axes)."""
    hit = jnp.array(False)
    yw, h, rr = sp.goal_w / 2 + sp.post_r, sp.goal_h + sp.post_r, sp.ball_r + sp.post_r
    for gx in (-sp.half, sp.half):
        for a, b in (((gx, -yw, 0.0), (gx, -yw, h)), ((gx, yw, 0.0), (gx, yw, h)), ((gx, -yw, h), (gx, yw, h))):
            a, b = jnp.array(a), jnp.array(b)
            ab = b - a
            q = a + jnp.clip(jnp.dot(pos - a, ab) / jnp.dot(ab, ab), 0.0, 1.0) * ab
            d = pos - q
            dist = jnp.linalg.norm(d)
            n = d / (dist + 1e-9)
            vn = jnp.dot(vel, n)
            c = (dist < rr) & (vn < 0)
            vel = jnp.where(c, vel - (1.0 + sp.e_post) * vn * n, vel)
            pos = jnp.where(c, q + n * rr, pos)
            hit = hit | c
    return pos, vel, hit


def _walls(sp: TeamSport, prev, pos, vel, active):
    """Boards along both sidelines and the goal lines (except the goal mouths); the goal net
    absorbs a ball that went in."""
    r = sp.ball_r
    side = active & (jnp.abs(pos[1]) > sp.hw - r) & (pos[1] * vel[1] > 0)
    vel = jnp.where(side, jnp.array([vel[0] * sp.wall_t, -sp.e_wall * vel[1], vel[2]]), vel)
    pos = pos.at[1].set(jnp.clip(pos[1], -(sp.hw - r), sp.hw - r))
    mouth = (jnp.abs(pos[1]) < sp.goal_w / 2) & (pos[2] < sp.goal_h)
    end = (active & (jnp.abs(pos[0]) > sp.half - r) & (pos[0] * vel[0] > 0) & ~mouth
           & (jnp.abs(prev[0]) <= sp.half))
    vel = jnp.where(end, jnp.array([-sp.e_wall * vel[0], vel[1] * sp.wall_t, vel[2]]), vel)
    pos = jnp.where(end, pos.at[0].set(jnp.sign(pos[0]) * (sp.half - r)), pos)
    # inside the goal: the net stops the ball
    inside = jnp.abs(pos[0]) > sp.half
    lim = jnp.array([sp.half + sp.goal_d - r, sp.goal_w / 2 - r, sp.goal_h - r])
    clipped = jnp.clip(pos, jnp.array([-lim[0], -lim[1], 0.0]), lim)
    caught = inside & jnp.any(clipped != pos)
    pos = jnp.where(inside, clipped, pos)
    vel = jnp.where(caught, vel * 0.1, vel)
    return pos, vel, side | end


def fly(sp: TeamSport, pos, vel, steps=PRED_STEPS, dt=PRED_DT):
    """Coarse forward sim of the free ball (drag, floor bounces, rolling, side boards; no
    players, net or goals). Returns positions (steps, 3) at dt, 2 dt, ..."""
    def body(c, _):
        p, v = c
        s = jnp.linalg.norm(v)
        v = (v + jnp.array([0.0, 0.0, -G]) * dt) / (1.0 + sp.drag_k * s * dt)   # implicit drag
        p = p + v * dt
        floor = (p[2] <= sp.ball_r) & (v[2] < 0)
        roll = floor & (-v[2] * sp.e_floor < ROLL_VZ)
        b_vel, _ = env.floor_bounce(sp, v, jnp.zeros(3))
        v = jnp.where(roll, v.at[2].set(0.0), jnp.where(floor, b_vel, v))
        vh = jnp.linalg.norm(v[:2])
        k = jnp.where(roll, jnp.maximum(vh - sp.roll_k * G * dt, 0.0) / (vh + 1e-9), 1.0)
        v = v * jnp.array([k, k, 1.0])
        p = p.at[2].set(jnp.maximum(p[2], sp.ball_r))
        if sp.kind == "soccer":
            for ax, lim in ((0, sp.half), (1, sp.hw)):
                out = (jnp.abs(p[ax]) > lim - sp.ball_r) & (p[ax] * v[ax] > 0)
                v = jnp.where(out, v.at[ax].set(-sp.e_wall * v[ax]), v)
                p = p.at[ax].set(jnp.clip(p[ax], -(lim - sp.ball_r), lim - sp.ball_r))
        return (p, v), p

    _, traj = jax.lax.scan(body, (pos, vel), None, length=steps)
    return traj


def _update_pred(sp: TeamSport, st: State) -> State:
    traj = fly(sp, st.ball_pos, st.ball_vel)
    if sp.kind == "soccer":
        k = int(round(1.0 / PRED_DT)) - 1
        pred = jnp.array([traj[k, 0], traj[k, 1], 1.0])
    else:
        down = traj[:, 2] <= sp.ball_r + 1e-3
        k = jnp.argmax(down)
        pred = jnp.where(down.any(), jnp.array([traj[k, 0], traj[k, 1], (k + 1) * PRED_DT]),
                         jnp.array([traj[-1, 0], traj[-1, 1], PRED_STEPS * PRED_DT]))
    held = (st.phase == SET) | (st.holder >= 0)
    pred = jnp.where(held, jnp.array([st.ball_pos[0], st.ball_pos[1], 0.0]), pred)
    return st._replace(pred=pred)


# ---------------------------------------------------------------------------
# kick-off / serve placement

def _bb_place(sp: TeamSport, st: State, team, inbound) -> State:
    """Basketball restart: a check ball behind the top of the arc, or (after a made basket,
    `inbound`) the ball under the basket, for `team`; the players take turns to start it.
    Defenders stand between their player and the basket (sagging off after a make)."""
    N, P = sp.n, n_players(sp)
    bx = sp.basket_x
    off = jnp.where(inbound, jnp.array([[bx + 0.9, 0.0], [-1.2, 5.1], [-1.2, -5.1]]),
                    jnp.array([[CHECK_X, 0.0], [-1.2, 5.1], [2.6, -6.9]]))
    basket = jnp.array([bx, 0.0])
    guard = off + 1.3 * (basket - off) / jnp.linalg.norm(basket - off, axis=1, keepdims=True)
    dfn = jnp.where(inbound, jnp.array([[2.0, 0.0], [0.0, 3.8], [0.0, -3.8]]), guard)
    j = st.point_idx % N
    off = off[(jnp.arange(N) - j) % N]          # player j takes the restart
    dfn = dfn[(jnp.arange(N) - j) % N]
    pos = jnp.where(team == 0, jnp.concatenate([off, dfn]), jnp.concatenate([dfn, off]))
    h = team * N + j
    zp = jnp.zeros(P)
    st = st._replace(
        p_pos=pos, p_vel=jnp.zeros((P, 2)), p_z=zp, p_vz=zp, p_recover=zp, holder=jnp.int32(h),
        hold_t=jnp.float32(0.0), last_touch=jnp.int32(h), phase=jnp.int32(SET), phase_t=jnp.float32(0.0),
        t=jnp.float32(0.0), kick_team=jnp.int32(team), server=jnp.int32(h), winner=jnp.int32(-1),
        reason=jnp.int32(R_NONE), shot_clock=jnp.float32(sp.shot_clock), poss=jnp.int32(team),
        clear=jnp.asarray(inbound), shot_live=jnp.array(False), shot_val=jnp.int32(0), rim_hit=jnp.array(False),
        bb_hold=jnp.array(True), ball_vel=jnp.zeros(3))
    return st._replace(ball_pos=_bb_hold_spot(sp, pos[h], basket - pos[h], 0.0, scale(st.body)[h]))


def _bb_hold_spot(sp: TeamSport, pos, fwd, z, s=1.0):
    """Where a held ball sits: in front of the chest, or overhead in a jump (z > 0); s: height scale."""
    f = fwd / (jnp.linalg.norm(fwd) + 1e-9)
    return jnp.array([pos[0] + 0.3 * f[0], pos[1] + 0.3 * f[1], 1.2 * s + z + 0.9 * s * jnp.clip(z / 0.15, 0.0, 1.0)])


def _serve_spot(sp: TeamSport, st: State, srv):
    """Volleyball: the ball in server srv's hand, in front of the hitting shoulder, ready to toss."""
    mt = M[srv // sp.n]
    ys = jnp.where(srv % sp.n == 0, 1.5, -1.5)
    return jnp.array([(-(sp.half + sp.serve_back) + 0.35) * mt, ys * mt - TOSS_SIDE * st.body[srv, 2] * mt,
                      sp.serve_z * scale(st.body)[srv] - TOSS_BELOW])


def place(sp: TeamSport, st: State, team, server=0) -> State:
    """Set up a kick-off by `team` (soccer) or a serve by `team`'s player `server`."""
    N = sp.n
    if sp.kind == "basketball":
        return _bb_place(sp, st, team, False)
    if sp.kind == "soccer":
        kf, df = jnp.array(sp.kick_form), jnp.array(sp.def_form)
        own0 = jnp.where(team == 0, kf, df)
        own1 = jnp.where(team == 1, kf, df)
        ball = jnp.array([0.0, 0.0, sp.ball_r])
        srv = team * N
    else:
        ys = jnp.where(server == 0, 1.5, -1.5)
        j = jnp.arange(N)[:, None]
        serving = jnp.where(j == server, jnp.array([-(sp.half + sp.serve_back), 1.0]) * jnp.array([1.0, ys]),
                            jnp.array([-1.0, -0.7 * ys]))
        recv = jnp.stack([jnp.array([-5.5, 2.0 - 4.0 * k / max(N - 1, 1)]) for k in range(N)])
        own0 = jnp.where(team == 0, serving, recv)
        own1 = jnp.where(team == 1, serving, recv)
        srv = team * N + server
        ball = _serve_spot(sp, st, srv)
    P = n_players(sp)
    zp = jnp.zeros(P)
    return st._replace(
        ball_pos=ball, ball_vel=jnp.zeros(3), p_pos=jnp.concatenate([own0, -own1]), p_vel=jnp.zeros((P, 2)),
        p_z=zp, p_vz=zp, p_recover=zp, holder=jnp.int32(-1), hold_t=jnp.float32(0.0),
        last_touch=jnp.int32(-1), touches=jnp.int32(0), block_last=jnp.array(False), is_serve=jnp.array(False),
        phase=jnp.int32(SET), phase_t=jnp.float32(0.0), t=jnp.float32(0.0),
        kick_team=jnp.int32(team), server=jnp.int32(srv), winner=jnp.int32(-1), reason=jnp.int32(R_NONE),
    )


def init_state(sp: TeamSport, key, team=0) -> State:
    P = n_players(sp)
    z = jnp.zeros
    st = State(
        ball_pos=z(3), ball_vel=z(3), p_pos=z((P, 2)), p_vel=z((P, 2)), p_z=z(P), p_vz=z(P),
        p_touch=jnp.full(P, 9.0), p_recover=z(P), holder=jnp.int32(-1), hold_t=jnp.float32(0.0),
        last_touch=jnp.int32(-1), touches=jnp.int32(0), block_last=jnp.array(False), is_serve=jnp.array(False),
        phase=jnp.int32(SET), phase_t=jnp.float32(0.0), t=jnp.float32(0.0), clock=jnp.float32(0.0),
        half=jnp.int32(0), kick_team=jnp.int32(team), first_kick=jnp.int32(team), server=jnp.int32(0),
        srv_last=jnp.array([-1, -1], jnp.int32).at[team].set(0), goals=jnp.zeros(2, jnp.int32),
        winner=jnp.int32(-1), reason=jnp.int32(R_NONE), point_idx=jnp.int32(0), pred=z(3), key=key,
        shot_clock=jnp.float32(sp.shot_clock), poss=jnp.int32(-1), clear=jnp.array(False),
        shot_live=jnp.array(False), shot_val=jnp.int32(0), rim_hit=jnp.array(False), bb_hold=jnp.array(False),
        ot_base=jnp.zeros(2, jnp.int32), body=jnp.asarray(np.tile(tr.DEFAULT, (P, 1))), p_tired=z(P),
    )
    return _update_pred(sp, place(sp, st, team, 0))


def start_point(sp: TeamSport, st: State, team) -> State:
    """Kick-off by `team`, or a serve by `team`'s next server in its rotation (a new set);
    basketball: a check ball for `team`."""
    nxt = (st.srv_last[team] + 1) % sp.n
    if sp.kind == "volleyball":
        st = st._replace(srv_last=st.srv_last.at[team].set(nxt))
    return _update_pred(sp, place(sp, st, team, nxt))


def next_point(sp: TeamSport, st: State) -> State:
    """After a point/goal/half: the next kick-off or serve.

    Soccer: the team that conceded kicks off; the other team kicks off the second half;
    after full time a new match starts. Volleyball: the rally winner serves; when a team
    wins the serve back, its other player serves (rotation). Basketball: after a made basket
    the other team gets the ball under the basket, after a dead ball (violation, out) the team
    the point decided gets a check ball (st.kick_team); a game ends at 21, or after 10 minutes
    unless tied: then overtime until a team has scored 2 more points (FIBA 3x3 art. 6)."""
    i = st.point_idx + 1
    if sp.kind == "basketball":
        made = (st.reason == R_ONE) | (st.reason == R_TWO)
        full = st.reason == R_FULL
        tied = st.goals[0] == st.goals[1]
        ot_done = (st.half == 1) & made & ((st.goals - st.ot_base).max() >= 2)
        over = (st.goals.max() >= sp.game_to) | (full & ~tied) | ot_done
        to_ot = full & tied
        first = jnp.where(over, 1 - st.first_kick, st.first_kick)
        team = jnp.where(over, first, jnp.where(to_ot, 1 - st.first_kick, st.kick_team))
        st = st._replace(point_idx=i, first_kick=first, goals=jnp.where(over, 0, st.goals),
                         clock=jnp.where(over, 0.0, st.clock), half=jnp.where(over, 0, jnp.where(to_ot, 1, st.half)),
                         ot_base=jnp.where(to_ot, st.goals, st.ot_base))
        return _update_pred(sp, _bb_place(sp, st, team, made & ~over))
    if sp.kind == "soccer":
        full = st.reason == R_FULL
        half_t = st.reason == R_HALF
        first = jnp.where(full, 1 - st.first_kick, st.first_kick)
        k = jnp.where(full, first, jnp.where(half_t, 1 - st.first_kick,
                                              jnp.where(st.reason == R_GOAL, 1 - st.winner, st.kick_team)))
        st = st._replace(point_idx=i, first_kick=first, half=jnp.where(full, 0, jnp.where(half_t, 1, st.half)),
                         clock=jnp.where(full, 0.0, st.clock), goals=jnp.where(full, 0, st.goals))
        return _update_pred(sp, place(sp, st, k, 0))
    side_out = st.winner == 1 - st.kick_team
    team = jnp.where(side_out, st.winner, st.kick_team)
    nxt = (st.srv_last[team] + 1) % sp.n
    s = jnp.where(side_out, nxt, st.server % sp.n)
    st = st._replace(point_idx=i, srv_last=jnp.where(side_out, st.srv_last.at[team].set(nxt), st.srv_last))
    return _update_pred(sp, place(sp, st, team, s))


# ---------------------------------------------------------------------------
# one physics substep

def _first(winner, reason, cond, w, r):
    """Decide the point (w, reason r) where cond holds, unless it is already decided."""
    c = cond & (winner < 0)
    return jnp.where(c, w, winner), jnp.where(c, r, reason)


def _tire(sp: TeamSport, st: State, vcap):
    """Top speeds after tiring, and the tiredness after this substep (from the current speed)."""
    u = jnp.linalg.norm(st.p_vel, axis=1) / sp.p_vmax
    rate = jnp.where(u > REST_U, (u - REST_U) / (1.0 - REST_U) / TIRE_UP, -(REST_U - u) / REST_U / TIRE_DOWN)
    tired = jnp.clip(st.p_tired + rate * DT, 0.0, 1.0)
    return vcap * (1.0 - st.body[:, 5] * st.p_tired), tired


def _move(sp: TeamSport, st: State, act, vcap, m, grounded, setp):
    """Players run toward their desired velocity (no steering in the air) and push apart."""
    P = n_players(sp)
    des = act[:, 0:2]
    nd = jnp.linalg.norm(des, axis=1, keepdims=True)
    des = des / jnp.maximum(nd, 1.0) * vcap[:, None] * m[:, None]
    dv = des - st.p_vel
    dvn = jnp.linalg.norm(dv, axis=1, keepdims=True)
    dv = dv * jnp.minimum(1.0, sp.p_amax * DT / (dvn + 1e-9))
    p_vel = jnp.where(grounded[:, None], st.p_vel + dv, st.p_vel)      # no steering in the air
    p_vel = jnp.where(setp, 0.0, p_vel)
    p_pos = st.p_pos + p_vel * DT

    # player/player contact: push apart and cancel the closing speed
    d = p_pos[:, None] - p_pos[None]
    dist = jnp.linalg.norm(d, axis=-1) + jnp.eye(P) * 1e3
    nrm = d / dist[..., None]
    over = jnp.maximum(2 * sp.p_r - dist, 0.0)
    p_pos = p_pos + 0.5 * jnp.sum(over[..., None] * nrm, axis=1)
    closing = jnp.sum((p_vel[:, None] - p_vel[None]) * nrm, axis=-1)
    corr = jnp.where((over > 0) & (closing < 0), 0.5 * closing, 0.0)
    p_vel = p_vel - jnp.sum(corr[..., None] * nrm, axis=1)
    return p_pos, p_vel


def substep(sp: TeamSport, st: State, act, key):
    if sp.kind == "basketball":
        return _bb_substep(sp, st, act, key)
    soccer = sp.kind == "soccer"
    P = n_players(sp)
    idx = jnp.arange(P)
    team = teams(sp)
    m = M[team]
    keeper = keeper_mask(sp)
    play = st.phase == PLAY
    setp = st.phase == SET
    held = st.holder >= 0
    k_touch, k_block, k_rel, k_steal = jax.random.split(key, 4)
    zero3 = jnp.zeros(3)
    hs, ar, hand = scale(st.body), arm(st.body), st.body[:, 2]

    # --- players
    p_touch = st.p_touch + DT
    if soccer:
        lunge0 = (act[:, 2] > 0.5) & play & (st.p_recover <= 0) & (st.holder != idx)
        p_recover = jnp.where(lunge0, sp.tackle_time, jnp.maximum(st.p_recover - DT, 0.0))
        lunging = p_recover > sp.tackle_time - TACKLE_LUNGE
        vcap = sp.p_vmax * jnp.where(p_recover > 0, sp.tackle_speed, 1.0)
    else:
        lunge0 = jnp.zeros(P, bool)
        p_recover = st.p_recover
        vcap = jnp.full(P, sp.p_vmax)
    vcap, p_tired = _tire(sp, st, vcap)
    grounded = st.p_z <= 0.0
    p_pos, p_vel = _move(sp, st, act, vcap, m, grounded, setp)

    if soccer:
        lx, ly = sp.half - sp.p_r, sp.hw - sp.p_r
        own = jnp.clip(p_pos[:, 0] * m, -lx, lx)
        y = jnp.clip(p_pos[:, 1], -ly, ly)
        holding = st.holder == idx           # a keeper holding the ball stays in its area
        own = jnp.where(holding, jnp.minimum(own, -sp.half + sp.box_x), own)
        y = jnp.where(holding, jnp.clip(y, -sp.box_y, sp.box_y), y)
    else:
        own = jnp.clip(p_pos[:, 0] * m, -(sp.half + sp.x_back), -sp.p_x_min)
        y = jnp.clip(p_pos[:, 1], -(sp.hw + sp.y_side), sp.hw + sp.y_side)
    x = own * m
    p_vel = jnp.stack([jnp.where(x != p_pos[:, 0], 0.0, p_vel[:, 0]), jnp.where(y != p_pos[:, 1], 0.0, p_vel[:, 1])], 1)
    p_pos = jnp.stack([x, y], axis=1)

    p_vz = st.p_vz
    if sp.jump_v > 0:
        may = ~setp | (idx == st.server)     # the server may jump before a jump serve
        take_off = (act[:, 2] > 0.5) & grounded & may
        p_vz = jnp.where(take_off, sp.jump_v, p_vz)
        p_vel = jnp.where(take_off[:, None], JUMP_CARRY * p_vel, p_vel)
    p_vz = p_vz - G * DT
    p_z = st.p_z + p_vz * DT
    p_vz = jnp.where(p_z <= 0.0, 0.0, p_vz)
    p_z = jnp.maximum(p_z, 0.0)

    # --- contacts
    ball, bvel = st.ball_pos, st.ball_vel
    hd = jnp.linalg.norm(ball[None, :2] - p_pos, axis=1)
    rel_speed = jnp.linalg.norm(bvel[None] - jnp.concatenate([p_vel, p_vz[:, None]], 1), axis=1)
    trig = act[:, 3] > 0
    ready = p_touch >= sp.touch_cool
    zP = jnp.zeros(P, bool)
    if soccer:
        free = play & ~held
        kick = free & ready & trig & (p_recover <= 0) & (hd < sp.reach_r + ar) & (ball[2] < sp.reach_z * hs + p_z)
        tackle = free & ready & lunging & (hd < sp.tackle_r) & (ball[2] < 0.5)
        own_ball = ball[None, :2] * m[:, None]
        own_feet = p_pos * m[:, None]
        in_box = lambda q: (q[:, 0] <= -sp.half + sp.box_x) & (jnp.abs(q[:, 1]) <= sp.box_y)
        d_catch = jnp.linalg.norm(ball[None] - jnp.concatenate([p_pos, (1.0 * hs + p_z)[:, None]], 1), axis=1)
        catch = (free & ready & trig & keeper & (p_recover <= 0) & in_box(own_feet) & in_box(own_ball)
                 & (d_catch < sp.catch_r + ar) & (ball[2] < 2.4 * hs))
        # challenging a dribbler who has the ball under control only sometimes wins it
        lt = jnp.clip(st.last_touch, 0)
        shielded = ((st.last_touch >= 0) & (team != team[lt]) & (st.p_touch[lt] < SHIELD_T)
                    & (hd[lt] < sp.reach_r + ar[lt] + 0.25))
        won = jax.random.uniform(k_steal, (P,)) < jnp.where(tackle & ~kick, STEAL_TACKLE, STEAL_KICK)
        failed = (kick | tackle) & ~catch & shielded & ~won
        p_touch = jnp.where(failed, 0.0, p_touch)
        cand = (kick | tackle | catch) & ~failed
        dist_c = jnp.where(catch, d_catch, hd)
        reach = jnp.where(tackle & ~kick, sp.tackle_r, jnp.where(catch, sp.catch_r + ar, sp.reach_r + ar))
        blk = zP
    else:
        centre = jnp.concatenate([p_pos, (sp.reach_z * hs + p_z)[:, None]], 1)
        dist_c = jnp.linalg.norm(ball[None] - centre, axis=1)
        own_side = ball[0] * m <= sp.ball_r
        cand = play & ready & trig & (dist_c < sp.reach_r + ar) & own_side
        reach = sp.reach_r + ar
        catch = tackle = zP
        # block: airborne at the net with the hands where the opponents' ball is coming through
        prev_team = jnp.where(st.last_touch >= 0, team[jnp.clip(st.last_touch, 0)], -1)
        bx = ball[0] * m
        blk = (play & ready & (p_z > 0.1) & (p_pos[:, 0] * m > -0.9) & (bx > -0.35) & (bx < 0.15)
               & (jnp.abs(ball[1] - p_pos[:, 1]) < 0.55 + ar) & (ball[2] > sp.net_h - 0.15)
               & (ball[2] < p_z + sp.block_top * hs) & (bvel[0] * m < 0) & (prev_team != team))
    any_t = cand.any()
    who = jnp.argmin(jnp.where(cand, dist_c, 1e9))
    vmin, vmax, emin, emax = touch_range(sp, ball[2], p_z[who] > 0.05)
    if soccer:
        vmax = jnp.where(tackle[who] & ~kick[who], TACKLE_VMAX, vmax)
    # weak side: soccer, a low ball on the weak-foot side of the kick direction; volleyball, a
    # jumping (one-armed) hit with the ball on the far side from the hitting arm
    if soccer:
        az = jnp.arctan2(act[who, 7], act[who, 6])
        r = (ball[:2] - p_pos[who]) * m[who]                  # team frame, like the kick direction
        left = jnp.cos(az) * r[1] - jnp.sin(az) * r[0]       # > 0: the ball is left of the kick line
        weak = kick[who] & (ball[2] < 1.0) & (hand[who] * left > 0.1)
    else:
        strong = (ball[1] - p_pos[who, 1]) * (-m[who] * hand[who])
        weak = (p_z[who] > 0.05) & (strong < -0.1)
    weak = weak & (hand[who] != 0)
    diff = (0.5 * (dist_c[who] / reach[who]) ** 2 + jnp.clip(rel_speed[who] / 25.0, 0.0, 1.0)
            + jnp.where(weak, WEAK, 0.0))
    t_vel, t_speed = launch(sp, act[who], m[who], vmin, vmax, emin, emax, diff, k_touch)

    touch_ev = zP
    hold_t = st.hold_t
    holder = st.holder
    last_touch, touches, block_last, is_serve = st.last_touch, st.touches, st.block_last, st.is_serve
    phase, phase_t = st.phase, st.phase_t
    if soccer:
        kp = jnp.clip(st.holder, 0)
        hold_t = jnp.where(held, st.hold_t + DT, 0.0)
        release = held & play & trig[kp] & (st.hold_t >= HOLD_MIN)
        drop = held & (st.hold_t >= HOLD_MAX) & ~release
        r_vel, r_speed = launch(sp, act[kp], m[kp], 2.0, sp.throw_vmax, -10.0, 45.0, 0.2, k_rel)
        caught = any_t & catch[who]
        ball_vel = jnp.where(release, r_vel, jnp.where(drop, jnp.append(p_vel[kp], 0.0),
                             jnp.where(any_t & ~caught, t_vel, jnp.where(caught, zero3, bvel))))
        holder = jnp.where(caught, who, jnp.where(release | drop, -1, st.holder))
        toucher = jnp.where(release, kp, who)
        contact = any_t | release
        speed = jnp.where(release, r_speed, jnp.where(any_t & ~caught, t_speed, 0.0))
        kickoff = setp & (st.phase_t >= KICKOFF_DELAY)
        phase = jnp.where(kickoff, PLAY, phase)
        phase_t = jnp.where(kickoff, 0.0, phase_t)
        do_serve = kickoff
        double = four = jnp.array(False)
        block_hit = jnp.array(False)
        ball_pos = ball
    else:
        s = st.server
        zc = sp.serve_z * hs[s] + p_z[s]               # where the server's hand meets the ball
        released = setp & (st.phase_t >= TOSS_T)
        just = released & (st.phase_t < TOSS_T + DT)
        jump_toss = act[s, 3] > 0
        toss_v = jnp.array([jnp.where(jump_toss, JUMP_FWD, 0.0) * m[s], 0.0, jnp.where(jump_toss, V_JUMP, V_FLOAT)])
        bvel_t = jnp.where(just, toss_v, bvel)
        do_serve = released & ~just & (bvel[2] <= 0) & (ball[2] <= zc)
        jumpf = jnp.clip(p_z[s] / 0.3, 0.0, 1.0)
        s_vel, s_speed = launch(sp, act[s], m[s], sp.serve_vmin, sp.serve_vmax + (sp.serve_vmax_jump - sp.serve_vmax) * jumpf,
                                sp.serve_elev_min, sp.serve_elev_max, 0.3 * jumpf, k_touch)
        block_hit = blk.any()
        blocker = jnp.argmax(blk)
        touched = any_t & ~block_hit
        toucher = jnp.where(do_serve, s, jnp.where(block_hit, blocker, who))
        contact = do_serve | block_hit | touched
        u = jax.random.uniform(k_block, (2,))
        rb = -0.3 + 0.9 * u[0]        # < 0: the ball deflects on through the block
        b_vel = jnp.array([-rb * bvel[0], 0.5 * bvel[1], jnp.where(rb > 0.25, 0.4 * bvel[2], 1.0 + 4.0 * u[1])])
        ball_vel = jnp.where(do_serve, s_vel, jnp.where(block_hit, b_vel, jnp.where(touched, t_vel, bvel_t)))
        speed = jnp.where(do_serve, s_speed, jnp.where(block_hit, jnp.linalg.norm(b_vel),
                                                        jnp.where(touched, t_speed, 0.0)))
        same = (st.last_touch >= 0) & (team[jnp.clip(st.last_touch, 0)] == team[toucher])
        count = jnp.where(same, st.touches + 1, 1)
        rally_touch = block_hit | touched
        double = rally_touch & (st.last_touch == toucher) & ~st.block_last
        four = rally_touch & (count > 3)
        touches = jnp.where(do_serve, 3, jnp.where(rally_touch, count, st.touches))   # the serve is the team's last hit
        block_last = jnp.where(contact, block_hit, st.block_last)
        is_serve = jnp.where(do_serve, True, jnp.where(rally_touch, False, st.is_serve))
        phase = jnp.where(do_serve, PLAY, phase)
        phase_t = jnp.where(do_serve, 0.0, phase_t)
        # until the toss the ball is in the server's hand
        ball_pos = jnp.where(setp & ~released, ball.at[2].set(zc - TOSS_BELOW), ball)
    last_touch = jnp.where(contact, toucher, last_touch)
    p_touch = jnp.where(contact & (idx == toucher), 0.0, p_touch)
    touch_ev = contact & (idx == toucher)

    # --- ball flight (and the volleyball toss)
    flying = ((phase != SET) | (False if soccer else released)) & (holder < 0)
    acc = env.ball_accel(sp, ball_vel, zero3)
    v_n = jnp.where(flying, ball_vel + acc * DT, ball_vel)
    p_n = jnp.where(flying, ball_pos + v_n * DT, ball_pos)
    p_n, v_n, floor, bounce = _floor(sp, p_n, v_n, flying)
    wall = post = net = goal = jnp.array(False)
    winner, reason = jnp.int32(-1), jnp.int32(R_NONE)
    t = st.t + DT
    clock, goals = st.clock, st.goals

    if soccer:
        # body contact: the ball rebounds off players (and is pushed along by a runner); not off
        # the player who just kicked it, whose foot went through from behind the ball
        for j in range(P):
            dj = p_n[:2] - p_pos[j]
            hj = jnp.linalg.norm(dj)
            nj = dj / (hj + 1e-9)
            vn = jnp.dot(v_n[:2] - p_vel[j], nj)
            c = (flying & (hj < sp.p_r + sp.ball_r) & (p_n[2] < sp.body_h * hs[j] + p_z[j]) & (vn < 0)
                 & (p_touch[j] > 0.15))
            v_n = jnp.where(c, v_n.at[:2].add(-(1.0 + sp.e_body) * vn * nj), v_n)
            p_n = jnp.where(c, p_n.at[:2].set(p_pos[j] + nj * (sp.p_r + sp.ball_r)), p_n)
        p_n, v_n, post = _posts(sp, p_n, v_n)
        post = post & flying
        p_n, v_n, wall = _walls(sp, ball_pos, p_n, v_n, flying)
        # a keeper's ball sits in front of the chest
        kp2 = jnp.clip(holder, 0)
        hold_pos = jnp.array([p_pos[kp2, 0] + 0.45 * m[kp2], p_pos[kp2, 1], 1.1])
        p_n = jnp.where(holder >= 0, hold_pos, p_n)
        v_n = jnp.where(holder >= 0, jnp.append(p_vel[kp2], 0.0), v_n)
        mouth = (jnp.abs(p_n[1]) < sp.goal_w / 2) & (p_n[2] < sp.goal_h)
        goal = play & mouth & (jnp.abs(p_n[0]) > sp.half + sp.ball_r)
        scorer = jnp.where(p_n[0] > 0, 0, 1)
        winner, reason = _first(winner, reason, goal, scorer, R_GOAL)
        goals = goals + jnp.where(goal, jax.nn.one_hot(scorer, 2, dtype=jnp.int32), 0)
        clock = clock + jnp.where(play, DT, 0.0)
        end = play & (clock >= sp.half_len * (st.half + 1))
        winner, reason = _first(winner, reason, end, 2, jnp.where(st.half == 0, R_HALF, R_FULL))
    else:
        # net: the ball must cross above the tape and inside the antennae (at the sidelines)
        px = ball_pos[0]
        crossing = flying & (px * p_n[0] < 0)
        fr = px / (px - p_n[0] + 1e-12)
        yc = ball_pos[1] + fr * (p_n[1] - ball_pos[1])
        zc = ball_pos[2] + fr * (p_n[2] - ball_pos[2])
        span = jnp.abs(yc) <= sp.hw + 0.25        # the net is 8.5 m long
        into = crossing & span & (zc < sp.net_h - sp.ball_r)
        tape = crossing & span & ~into & (zc <= sp.net_h + sp.ball_r)
        p_n = jnp.where(into, p_n.at[0].set(jnp.sign(px) * 0.08), p_n)
        v_n = jnp.where(into, jnp.array([-0.15 * v_n[0], 0.5 * v_n[1], jnp.minimum(v_n[2], 0.0)]), v_n)
        v_n = jnp.where(tape, jnp.array([0.6 * v_n[0], v_n[1], 0.3 * jnp.abs(v_n[2]) + 0.3]), v_n)
        net = into | tape
        antenna = crossing & ~into & (jnp.abs(yc) > sp.hw)
        lt_team = jnp.where(last_touch >= 0, team[jnp.clip(last_touch, 0)], 0)
        t_team = team[toucher]
        winner, reason = _first(winner, reason, double & play, 1 - t_team, R_DOUBLE)
        winner, reason = _first(winner, reason, four & play, 1 - t_team, R_FOUR)
        nt = play & (p_z > 0.05) & (jnp.abs(p_pos[:, 0]) < sp.net_touch_x) & (jnp.abs(p_pos[:, 1]) <= sp.hw + 0.25)
        winner, reason = _first(winner, reason, nt.any(), 1 - team[jnp.argmax(nt)], R_NET_TOUCH)
        winner, reason = _first(winner, reason, antenna & play, 1 - lt_team, R_ANTENNA)
        side = jnp.where(p_n[0] > 0, 1, 0)
        inside = (jnp.abs(p_n[0]) <= sp.half) & (jnp.abs(p_n[1]) <= sp.hw)
        w_land = jnp.where(inside, 1 - side, 1 - lt_team)
        r_land = jnp.where(inside, jnp.where(lt_team == side, R_DROPPED, R_WINNER), R_OUT)
        winner, reason = _first(winner, reason, floor & play, w_land, r_land)
        winner, reason = _first(winner, reason, play & (t > sp.point_time_max), 2, R_TIMEOUT)

    ended = winner >= 0
    phase = jnp.where(ended, OVER, phase)
    phase_t = jnp.where(ended, 0.0, phase_t) + DT
    t = jnp.where(do_serve, 0.0, t)

    new = st._replace(
        ball_pos=p_n, ball_vel=v_n, p_pos=p_pos, p_vel=p_vel, p_z=p_z, p_vz=p_vz, p_touch=p_touch,
        p_recover=p_recover, p_tired=p_tired, holder=holder, hold_t=hold_t, last_touch=last_touch, touches=touches,
        block_last=block_last, is_serve=is_serve, phase=phase, phase_t=phase_t, t=t, clock=clock, goals=goals,
        winner=jnp.where(ended, winner, st.winner), reason=jnp.where(ended, reason, st.reason),
    )
    events = Events(
        touch=touch_ev, tackle=lunge0, block=touch_ev & block_hit, catch=touch_ev & catch,
        serve=do_serve, launch_speed=speed, bounce=bounce, wall=wall, post=post, net=net, goal=goal,
        point_end=ended, shot=zP, steal=zP,
    )
    return new, events


# ---------------------------------------------------------------------------
# basketball

def _rim(sp: TeamSport, pos, vel):
    """Bounce off the ring: a torus round the rim centre (tube radius rim_t). Returns the new
    pos, vel, the contact and whether it was a knock (not the ball settling in the net)."""
    c = jnp.array([sp.basket_x, 0.0, sp.rim_z])
    h = pos[:2] - c[:2]
    hn = jnp.linalg.norm(h)
    u = jnp.where(hn > 1e-6, h / (hn + 1e-12), jnp.array([1.0, 0.0]))
    q = c + jnp.array([u[0], u[1], 0.0]) * (sp.rim_r + sp.rim_t)      # nearest point of the tube's axis
    d = pos - q
    dist = jnp.linalg.norm(d)
    n = d / (dist + 1e-9)
    vn = jnp.dot(vel, n)
    rr = sp.ball_r + sp.rim_t
    hit = (dist < rr) & (vn < 0)
    vt = vel - vn * n
    vel = jnp.where(hit, 0.85 * vt - sp.e_rim * vn * n, vel)
    pos = jnp.where(hit, q + n * rr, pos)
    return pos, vel, hit, hit & (vn < -0.3)


def _board(sp: TeamSport, pos, vel):
    """Bounce off the backboard: a 3 cm slab, edges included (returns like _rim)."""
    lo = jnp.array([sp.board_x, -sp.board_w / 2, sp.board_z])
    hi = jnp.array([sp.board_x + 0.03, sp.board_w / 2, sp.board_z + sp.board_h])
    q = jnp.clip(pos, lo, hi)
    d = pos - q
    dist = jnp.linalg.norm(d)
    n = d / (dist + 1e-9)
    vn = jnp.dot(vel, n)
    hit = (dist < sp.ball_r) & (dist > 1e-6) & (vn < 0)
    vt = vel - vn * n
    vel = jnp.where(hit, 0.9 * vt - sp.e_board * vn * n, vel)
    pos = jnp.where(hit, q + n * sp.ball_r, pos)
    return pos, vel, hit, hit & (vn < -0.3)


def _unit2(v):
    return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def shot_noise(sp: TeamSport, d, pressure, run, vz):
    """(aim sigma rad, relative speed sigma) of a shot from d metres. The execution error is
    set as a miss at the rim (std, metres), split into aim (sideways) and speed (depth: the
    range goes with speed squared). It grows with distance, defender pressure (0..1.5),
    running faster than a layup or pull-up allows, and leaving the floor on the way up
    instead of near the top of the jump."""
    allow = jnp.where(d < 1.8, 3.5, 0.8)           # layups are taken on the move
    scale = 1.0 + sp.shot_def * pressure + sp.shot_move * jnp.maximum(run - allow, 0.0) + 0.15 * jnp.abs(vz)
    miss = (sp.shot_sig0 + sp.shot_sig1 * d) * scale
    r = jnp.maximum(d, 1.0)
    return miss / r, miss / (2.0 * r)


def shot_pressure(sp: TeamSport, p_pos, p_z, shooter, opp):
    """How closely the nearest defender contests a shooter: 1 at arm's length in front
    (between the shooter and the basket), fading by 1.6 m, more with a hand up (jumping)."""
    basket = jnp.array([sp.basket_x, 0.0])
    to = p_pos - p_pos[shooter]
    dd = jnp.linalg.norm(to, axis=-1)
    front = jnp.sum(_unit2(to) * _unit2(basket - p_pos[shooter]), axis=-1) > -0.2
    pr = jnp.clip((1.6 - dd) / 1.0, 0.0, 1.0) * front * jnp.where(p_z > 0.1, 1.5, 1.0)
    return jnp.max(jnp.where(opp, pr, 0.0))


def _bb_substep(sp: TeamSport, st: State, act, key):
    P = n_players(sp)
    idx = jnp.arange(P)
    team = teams(sp)
    play = st.phase == PLAY
    setp = st.phase == SET
    k_shot, k_pass, k_steal, k_block = jax.random.split(key, 4)
    basket = jnp.array([sp.basket_x, 0.0])
    hs, ar, hand = scale(st.body), arm(st.body), st.body[:, 2]
    f = lambda x: (jnp.clip(x, -1.0, 1.0) + 1.0) * 0.5

    # --- players
    h = st.holder
    held = h >= 0
    hc = jnp.clip(h, 0)
    is_h = idx == h
    p_touch = st.p_touch + DT
    p_recover = jnp.maximum(st.p_recover - DT, 0.0)
    vcap = jnp.where(is_h, jnp.where(st.bb_hold, sp.hold_vmax, sp.dribble_vmax), sp.p_vmax)
    vcap, p_tired = _tire(sp, st, vcap)
    grounded = st.p_z <= 0.0
    p_pos, p_vel = _move(sp, st, act, vcap, jnp.ones(P), grounded, setp)
    lim = jnp.array([sp.half - sp.p_r, sp.hw - sp.p_r])
    cl = jnp.clip(p_pos, -lim, lim)
    p_vel = jnp.where(cl != p_pos, 0.0, p_vel)
    p_pos = cl
    take_off = (act[:, 2] > 0.5) & grounded & play
    p_vz = jnp.where(take_off, sp.jump_v, st.p_vz)
    p_vel = jnp.where(take_off[:, None], JUMP_CARRY * p_vel, p_vel)
    p_vz = p_vz - G * DT
    p_z = st.p_z + p_vz * DT
    p_vz = jnp.where(p_z <= 0.0, 0.0, p_vz)
    p_z = jnp.maximum(p_z, 0.0)

    # --- the ball handler: pick up / dribble, shoot or pass (from the hands only)
    ball, bvel = st.ball_pos, st.ball_vel
    a = act[hc]
    a3 = a[3]
    in_hand = st.bb_hold | ((ball[2] >= 0.6) & (bvel[2] > 0))
    ready = p_touch >= sp.touch_cool
    rel = held & play & in_hand & (a3 > 0) & ready[hc]
    shoot = rel & (a3 > 0.5)
    start_drib = held & st.bb_hold & (a3 >= -0.5) & (a3 <= 0) & grounded[hc] & play
    pick = held & ~st.bb_hold & in_hand & ((a3 < -0.5) | ~grounded[hc] | take_off[hc] | setp)
    bb_hold = jnp.where(start_drib, False, jnp.where(pick, True, st.bb_hold))

    opp_h = team != team[hc]
    contact = jnp.array([p_pos[hc, 0], p_pos[hc, 1], p_z[hc] + jnp.where(shoot, sp.shot_z, 1.3) * hs[hc]])
    own_v = jnp.array([p_vel[hc, 0], p_vel[hc, 1], p_vz[hc]])
    # shot: speed and arc from the action, aimed at the rim, noise from the situation
    d_rim = jnp.linalg.norm(basket - contact[:2])
    press = shot_pressure(sp, p_pos, p_z, hc, opp_h)
    sig_az, sig_v = shot_noise(sp, d_rim, press, jnp.linalg.norm(p_vel[hc]), p_vz[hc])
    nz = jax.random.normal(k_shot, (2,))
    s_speed = (sp.shot_vmin + (sp.shot_vmax - sp.shot_vmin) * f(a[4])) * (1.0 + sig_v * nz[0])
    s_el = jnp.deg2rad(sp.shot_elev_min + (sp.shot_elev_max - sp.shot_elev_min) * f(a[5]))
    s_az = (jnp.arctan2(basket[1] - contact[1], basket[0] - contact[0]) + 0.1 * jnp.clip(a[6], -1.0, 1.0)
            + sig_az * nz[1])
    s_vel = s_speed * jnp.array([jnp.cos(s_el) * jnp.cos(s_az), jnp.cos(s_el) * jnp.sin(s_az), jnp.sin(s_el)])
    # a pass thrown across to the weak-hand side (from the handler's facing) is a little less accurate
    face = _unit2(jnp.where(jnp.linalg.norm(p_vel[hc]) > 0.5, p_vel[hc], basket - p_pos[hc]))
    pdir = jnp.array([jnp.cos(jnp.arctan2(a[7], a[6])), jnp.sin(jnp.arctan2(a[7], a[6]))])
    weak_pass = (hand[hc] != 0) & (hand[hc] * jnp.dot(pdir, jnp.array([face[1], -face[0]])) < -0.7)
    p_vel3, p_speed = launch(sp, a, 1.0, sp.touch_vmin, sp.touch_vmax_low, sp.elev_min, sp.elev_max,
                             0.5 * press + jnp.where(weak_pass, WEAK, 0.0), k_pass)
    # a shooter allows for his own drift (it costs accuracy instead: shot_noise); a pass carries it
    r_vel = jnp.where(shoot, s_vel, p_vel3 + own_v)
    r_speed = jnp.where(shoot, s_speed, p_speed)
    val = jnp.where(inside_arc(sp, p_pos[hc]), 1, 2)          # where the shooter stands at release

    # --- defence: steal from the handler, block a rising shot
    trig = act[:, 3] > 0
    d_ball = jnp.linalg.norm(ball[None, :2] - p_pos, axis=1)
    try_steal = (held & play & ~rel & trig & opp_h & (p_recover <= 0) & (d_ball < sp.steal_r + ar)
                 & (ball[2] < 1.7 * hs + p_z))
    won = try_steal & (jax.random.uniform(k_steal, (P,)) < jnp.where(st.bb_hold, sp.steal_hold, sp.steal_dribble))
    stole = won.any()
    stealer = jnp.argmin(jnp.where(won, d_ball, 1e9))
    free = ~held & play
    hands = jnp.concatenate([p_pos, (p_z + sp.reach_z * hs)[:, None]], 1)
    d_hands = jnp.linalg.norm(ball[None] - hands, axis=1)
    try_block = (free & trig & st.shot_live & (team != st.poss) & (bvel[2] > 0) & (p_recover <= 0)
                 & (d_hands < sp.reach_r + ar))
    ub = jax.random.uniform(k_block, (P + 3,))
    swat = try_block & (ub[:P] < BLOCK_P)
    blocked = swat.any()
    blocker = jnp.argmin(jnp.where(swat, d_hands, 1e9))
    p_recover = jnp.where(try_steal | try_block, sp.attempt_cool, p_recover)
    ub = ub[P:]
    out_dir = _unit2(ball[:2] - basket + 1e-3)
    b_vel = jnp.array([out_dir[0] * (2.0 + 3.0 * ub[0]) - out_dir[1] * 3.0 * (ub[1] - 0.5),
                       out_dir[1] * (2.0 + 3.0 * ub[0]) + out_dir[0] * 3.0 * (ub[1] - 0.5), -2.0 + 4.0 * ub[2]])

    # --- catching a free ball (a pass, rebound or loose ball) in the hands' reach; a shot only
    # after it has touched something or comes down below the rim (no goaltending)
    catchable = free & (~st.shot_live | ((bvel[2] < 0) & (ball[2] < sp.rim_z - 0.25)))
    rel_v = jnp.linalg.norm(bvel[None] - jnp.concatenate([p_vel, p_vz[:, None]], 1), axis=1)
    can = (catchable & ready & (d_ball < sp.catch_r + ar) & (ball[2] > 0.15) & (ball[2] < p_z + sp.catch_top * hs)
           & (rel_v < 15.0))
    caught = can.any() & ~blocked
    catcher = jnp.argmin(jnp.where(can, d_ball, 1e9))

    gain = stole | caught
    g = jnp.where(stole, stealer, catcher)
    change = gain & (team[g] != st.poss)
    toucher = jnp.where(rel, hc, jnp.where(stole, stealer, jnp.where(blocked, blocker, catcher)))
    touched = rel | stole | blocked | caught
    poss = jnp.where(gain, team[g], st.poss)
    clear = jnp.where(change, True, st.clear)      # defensive rebound, steal, interception, recovered block
    shot_clock = jnp.where(change | (gain & st.rim_hit), sp.shot_clock, st.shot_clock)
    rim_hit = jnp.where(gain | rel, False, st.rim_hit)
    shot_live = jnp.where(rel, shoot, jnp.where(gain | blocked, False, st.shot_live))
    shot_val = jnp.where(shoot, val, jnp.where(gain, 0, st.shot_val))
    holder = jnp.where(rel, -1, jnp.where(gain, g, h))
    bb_hold = jnp.where(gain, True, bb_hold)
    last_touch = jnp.where(touched, toucher, st.last_touch)
    p_touch = jnp.where(touched & (idx == toucher), 0.0, p_touch)
    speed = jnp.where(rel, r_speed, jnp.where(blocked, jnp.linalg.norm(b_vel), 0.0))

    kickoff = setp & (st.phase_t >= KICKOFF_DELAY)
    phase = jnp.where(kickoff, PLAY, st.phase)
    phase_t = jnp.where(kickoff, 0.0, st.phase_t)

    # --- the ball: held at the chest, dribbled (real vertical flight and floor bounce, kept
    # under the hand horizontally), or free
    hn = jnp.clip(holder, 0)
    fwd = jnp.where(jnp.linalg.norm(p_vel[hn]) > 0.5, p_vel[hn], basket - p_pos[hn])
    fu = _unit2(fwd)
    hold_pos = _bb_hold_spot(sp, p_pos[hn], fu, p_z[hn], hs[hn])
    side = jnp.where(hand[hn] < 0, -1.0, 1.0)                              # the dribbling hand
    drib_xy = p_pos[hn] + 0.25 * fu + 0.3 * side * jnp.array([fu[1], -fu[0]])
    dz, dvz = ball[2], bvel[2]
    dz, dvz = jnp.where(start_drib, sp.hand_z, dz), jnp.where(start_drib, -sp.push_v, dvz)
    dvz = dvz - G * DT
    dz = dz + dvz * DT
    d_bounce = (dz <= sp.ball_r) & (dvz < 0)
    dvz = jnp.where(d_bounce, -sp.e_floor * dvz, dvz)
    dz = jnp.maximum(dz, sp.ball_r)
    top = (dz >= sp.hand_z) & (dvz > 0) & ~pick
    dz, dvz = jnp.where(top, sp.hand_z, dz), jnp.where(top, -sp.push_v, dvz)
    dribbling = (holder >= 0) & ~bb_hold
    d_bounce = d_bounce & dribbling
    ctrl_pos = jnp.where(dribbling, jnp.array([drib_xy[0], drib_xy[1], dz]), hold_pos)
    ctrl_vel = jnp.where(dribbling, jnp.array([p_vel[hn, 0], p_vel[hn, 1], dvz]), jnp.append(p_vel[hn], p_vz[hn]))

    flying = holder < 0
    ball0 = jnp.where(rel, contact, ball)
    vel0 = jnp.where(rel, r_vel, jnp.where(blocked, b_vel, bvel))
    acc = env.ball_accel(sp, vel0, jnp.zeros(3))
    v_n = vel0 + acc * DT
    p_n = ball0 + v_n * DT
    p_n, v_n, floor, bounce = _floor(sp, p_n, v_n, flying)
    for j in range(P):     # bodies (not the player who just let go of it)
        dj = p_n[:2] - p_pos[j]
        hj = jnp.linalg.norm(dj)
        nj = dj / (hj + 1e-9)
        vn = jnp.dot(v_n[:2] - p_vel[j], nj)
        c = (flying & (hj < sp.p_r + sp.ball_r) & (p_n[2] < sp.body_h * hs[j] + p_z[j]) & (vn < 0)
             & (p_touch[j] > 0.15))
        v_n = jnp.where(c, v_n.at[:2].add(-(1.0 + sp.e_body) * vn * nj), v_n)
        p_n = jnp.where(c, p_n.at[:2].set(p_pos[j] + nj * (sp.p_r + sp.ball_r)), p_n)
    p_n, v_n, rim, rim_knock = _rim(sp, p_n, v_n)
    p_n, v_n, board, board_knock = _board(sp, p_n, v_n)
    rim, board = rim & flying, board & flying
    # the net slows a ball that dropped through the ring
    radial = jnp.linalg.norm(p_n[:2] - basket)
    in_net = flying & (radial < sp.rim_r) & (p_n[2] < sp.rim_z) & (p_n[2] > sp.rim_z - 0.45)
    v_n = jnp.where(in_net, v_n * jnp.array([1.0 - 20.0 * DT, 1.0 - 20.0 * DT, 1.0 - 4.0 * DT]), v_n)
    made = flying & play & (ball0[2] > sp.rim_z) & (p_n[2] <= sp.rim_z) & (radial < sp.rim_r)
    p_n = jnp.where(flying, p_n, ctrl_pos)
    v_n = jnp.where(flying, v_n, ctrl_vel)
    shot_live = shot_live & ~((rim | board | floor) & flying)
    shot_clock = jnp.where(rim, sp.shot_clock, shot_clock)
    rim_hit = rim_hit | rim

    # --- clearing: the team in control has the ball behind the arc
    hb = jnp.clip(holder, 0)
    clear = clear & ~((holder >= 0) & (team[hb] == poss) & ~inside_arc(sp, p_pos[hb]))

    # --- decisions
    winner, reason = jnp.int32(-1), jnp.int32(R_NONE)
    nxt = 1 - jnp.clip(poss, 0)
    counted = made & ~clear
    pv = jnp.where(shot_val > 0, shot_val, 1)
    winner, reason = _first(winner, reason, counted, poss, jnp.where(pv == 2, R_TWO, R_ONE))
    winner, reason = _first(winner, reason, made & clear, 2, R_NOT_CLEARED)
    goals = st.goals + jnp.where(counted, jax.nn.one_hot(jnp.clip(poss, 0), 2, dtype=jnp.int32) * pv, 0)
    outside = (jnp.abs(p_n[0]) >= sp.half) | (jnp.abs(p_n[1]) >= sp.hw)
    out = play & floor & flying & outside
    lt_team = team[jnp.clip(last_touch, 0)]
    nxt = jnp.where(winner < 0, jnp.where(out, 1 - lt_team, nxt), nxt)
    winner, reason = _first(winner, reason, out, 2, R_OUT)
    shot_clock = jnp.where(play & (poss >= 0) & ~rim_hit, shot_clock - DT, shot_clock)
    violation = play & (shot_clock <= 0) & ~shot_live & (poss >= 0)
    winner, reason = _first(winner, reason, violation, 2, R_SHOT_CLOCK)
    clock = st.clock + jnp.where(play, DT, 0.0)
    end = play & (st.half == 0) & (clock >= sp.game_len)
    winner, reason = _first(winner, reason, end, 2, R_FULL)

    ended = winner >= 0
    phase = jnp.where(ended, OVER, phase)
    phase_t = jnp.where(ended, 0.0, phase_t) + DT
    t = jnp.where(kickoff, 0.0, st.t + DT)
    new = st._replace(
        ball_pos=p_n, ball_vel=v_n, p_pos=p_pos, p_vel=p_vel, p_z=p_z, p_vz=p_vz, p_touch=p_touch,
        p_recover=p_recover, p_tired=p_tired, holder=holder, last_touch=last_touch, phase=phase, phase_t=phase_t, t=t,
        clock=clock, goals=goals, winner=jnp.where(ended, winner, st.winner),
        reason=jnp.where(ended, reason, st.reason), kick_team=jnp.where(ended, nxt, st.kick_team),
        shot_clock=jnp.maximum(shot_clock, 0.0), poss=poss, clear=clear, shot_live=shot_live, shot_val=shot_val,
        rim_hit=rim_hit, bb_hold=bb_hold,
    )
    who = idx == toucher
    events = Events(
        touch=touched & who, tackle=jnp.zeros(P, bool), block=blocked & who, catch=(caught | stole) & who,
        serve=kickoff, launch_speed=speed, bounce=bounce | d_bounce, wall=board & board_knock,
        post=rim & rim_knock, net=made,
        goal=counted, point_end=ended, shot=shoot & who, steal=stole & who,
    )
    return new, events


# ---------------------------------------------------------------------------
# decision step

def step(sp: TeamSport, st: State, act, collect_frames: bool = False):
    """Advance one decision step (SUBSTEPS physics steps); act is (2N, ACT_DIM).

    Returns (state, events any-ed over the substeps, (frames, per-substep events) or None)."""
    act = jnp.clip(act, -1.0, 1.0)
    key, sub = jax.random.split(st.key)
    st = st._replace(key=key)

    def body(s, i):
        s, ev = substep(sp, s, act, jax.random.fold_in(sub, i))
        frame = ((s.ball_pos, s.ball_vel, s.p_pos, s.p_vel, s.p_z, s.p_touch, s.phase, s.holder)
                 if collect_frames else None)
        return s, (ev, frame)

    st, (evs, frames) = jax.lax.scan(body, st, jnp.arange(SUBSTEPS))
    agg = Events(*[(x.any(0) if x.dtype == bool else x.max(0)) for x in evs])
    st = _update_pred(sp, st)
    return st, agg, (frames, evs) if collect_frames else None


def rewards(sp: TeamSport, st: State, ev: Events):
    """Zero-sum team reward (+1/-1 for every player of the team) for a goal or a point
    (basketball: +-2 for a 2-pointer)."""
    w = st.winner
    r0 = jnp.where(w == 0, 1.0, jnp.where(w == 1, -1.0, 0.0)) * point_value(sp, st)
    r = jnp.where(teams(sp) == 0, r0, -r0)
    return jnp.where(ev.point_end, r, 0.0)


# ---------------------------------------------------------------------------
# observations

def observe(sp: TeamSport, st: State, traits: bool = False):
    """(2N, obs_dim(sp, traits)) observations, each in the player's team frame (attacking +x).

    Layout: self (9), ball (12), teammates then opponents (6 each, each group sorted by
    distance to this player, so the order of player indices does not matter), game (10).
      self: position / half, velocity / vmax, height, [time since its last touch (<= 1 s),
            tackle or (basketball) steal/block cool-down, keeper flag, vertical speed / 3]
      ball: position / (half, half, 5 m), velocity / 20, offset from this player / half,
            prediction (soccer: where in 1 s; else the next floor contact x, y / half, s / 3)
      each other player: offset / half, velocity / vmax, height, keeper flag
    Basketball: the frame is the world frame for both teams (one basket, at (basket_x, 0)),
    the keeper flag is "has the ball", and the game block is: restart pending, our ball, I have
    it, point over, shot clock / 12, we must clear, they must clear, game clock / 600, score
    difference / 10 (clipped to +-1), a shot is in the air.
    With traits, appended: own (height - H_REF) / 0.1, (span - H_REF) / 0.1, hand, then the
    teammates' and the opponents' (height - H_REF) / 0.1 in the same distance order as their
    blocks; volleyball's ball offset is then from this player's own reach centre."""
    N, P = sp.n, n_players(sp)
    L = sp.half
    team = teams(sp)
    keeper = keeper_mask(sp).astype(jnp.float32)
    if sp.kind == "basketball":
        keeper = (jnp.arange(P) == st.holder).astype(jnp.float32)
    lt_team = jnp.where(st.last_touch >= 0, team[jnp.clip(st.last_touch, 0)], -1)
    out = []
    for i in range(P):
        T = i // N
        mm = mirror(sp)[T]
        f2, f3 = jnp.array([mm, mm]), jnp.array([mm, mm, 1.0])
        pos, vel = st.p_pos * f2, st.p_vel * f2
        me = pos[i]
        b = st.ball_pos * f3
        rz = sp.reach_z * scale(st.body)[i] if traits else sp.reach_z
        rel = b - jnp.array([me[0], me[1], (rz if sp.kind == "volleyball" else 0.0) + st.p_z[i]])
        ht = (st.body[:, 0] - tr.H_REF) / 0.1

        def order(js):
            js = jnp.array(js, jnp.int32)
            return js[jnp.argsort(jnp.linalg.norm(pos[js] - me, axis=1))]

        def group(js):
            return jnp.concatenate([(pos[js] - me) / L, vel[js] / sp.p_vmax, st.p_z[js][:, None],
                                    keeper[js][:, None]], axis=1).ravel()

        mates = order([j for j in range(T * N, T * N + N) if j != i])
        opps = order(list(range((1 - T) * N, (1 - T) * N + N)))
        mine = lt_team == T
        if sp.kind == "soccer":
            game = [st.phase == SET, st.kick_team == T, st.phase == OVER, st.holder == i,
                    (st.holder >= 0) & (team[jnp.clip(st.holder, 0)] == T),
                    (st.holder >= 0) & (team[jnp.clip(st.holder, 0)] != T),
                    st.clock / (2 * sp.half_len), st.half, jnp.clip(st.goals[T] - st.goals[1 - T], -3, 3) / 3.0, mine]
        elif sp.kind == "basketball":
            ours = st.poss == T
            game = [st.phase == SET, ours, st.holder == i, st.phase == OVER, st.shot_clock / sp.shot_clock,
                    st.clear & ours, st.clear & (st.poss == 1 - T), st.clock / sp.game_len,
                    jnp.clip(st.goals[T] - st.goals[1 - T], -10, 10) / 10.0, st.shot_live]
        else:
            game = [st.phase == SET, st.kick_team == T, st.server == i, st.phase == OVER,
                    jnp.where(mine, st.touches, 0) / 3.0, st.last_touch == i, (lt_team >= 0) & ~mine,
                    st.block_last, b[0] < 0, st.is_serve]
        out.append(jnp.concatenate([
            me / L, vel[i] / sp.p_vmax, st.p_z[i:i + 1],
            jnp.stack([jnp.minimum(st.p_touch[i], 1.0), st.p_recover[i], keeper[i], st.p_vz[i] / 3.0]),
            b / jnp.array([L, L, 5.0]), st.ball_vel * f3 / 20.0, rel / L,
            st.pred[:2] * f2 / L, jnp.minimum(st.pred[2:3], 3.0) / 3.0,
            group(mates), group(opps),
            jnp.stack([jnp.asarray(g, jnp.float32) for g in game]),
            *([ht[i:i + 1], (st.body[i, 1:2] - tr.H_REF) / 0.1, st.body[i, 2:3], ht[mates], ht[opps]] if traits else []),
        ]))
    return jnp.stack(out)
