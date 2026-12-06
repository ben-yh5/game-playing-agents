"""Hand-written team strategies for soccer, beach volleyball and 3x3 basketball.

Everything is worked out in the team's own frame (attacking +x), once per decision for the
whole team, so roles are consistent: soccer picks who presses the ball, who supports or
marks and what the keeper does; volleyball picks who receives, sets, attacks and blocks.
Every player plays to its own body: its reach (height, arm span) and its strong side (it
sets the ball up on its kicking foot or hitting arm); the tallest player blocks (volleyball)
and crashes the boards (basketball).

A style (STYLES, one (S,) array in [0, 1] per team) changes how a team plays: 0.5 is about the
default bot, 0 and 1 are the human extremes of each dimension, and each costs something at both
ends. Styled teams also move more like people: off the ball they stand still within DEADBAND of
their spot and jog (JOG of top speed) when the play is far away. style=None is the original bot.
"""
import jax
import jax.numpy as jnp

from . import team_env as te
from .team_sports import TeamSport

G = te.G
PLAN_DT = 0.05
ATTACK_Z = 3.15        # spike contact height: a downward hit over the net needs ~3 m
# styled teams: off the ball, stand still this close to the target spot (basketball: none, it
# made the offence clearly worse: spacers that stop short get the ball stolen more)
DEADBAND = {"soccer": 0.25, "volleyball": 0.12, "basketball": 0.0}
JOG = 0.6              # ... and jog at this share of top speed when the ball is far away
RUSH_DEG = 8.0         # soccer: extra aim error (sd, degrees) of a touch with an opponent at 0.5 m
TRAFFIC_DEG = 10.0      # ... and of a shot through a lane with no room at all
LONG_DEG = 4.0         # ... and of a shot per 6 m beyond 8 m
HEAVY_DEG = 8.0        # ... and of the longest dribbling touch
TURN_RUN = 2.5         # ... running faster than this (m/s), a ball wanted behind the run is first turned
TURN_DEG = 70.0        # ... with a touch this far across the body from the run
LAYOFF_P = 0.15        # ... except for a first-time lay-off or backheel under pressure, this often
BACK_PASS = 2.0        # ... and a pass behind the run counts this much less (at 5 m/s, straight back)
CARRY_V = 0.85         # ... a dribbler's top speed, as a share of his top speed without the ball
OFF_BALANCE = 0.35    # basketball: a defender who just reached moves at this share of top speed meanwhile
READ_ERR = 2.0         # volleyball: an attacker reads the open court only to within this (m)
SPIKE_W = (0.1, 0.35, 0.6)   # ... a spike favours speed over landing on its spot this much (style 0, 0.5, 1)
SET_OFF = (-0.6, -1.2)  # ... the set comes down this far off the net (tight .. off), per point
SET_WIDE = (0.8, 1.6)   # ... and this far along the net from the setter
ON_TWO = 0.12          # ... and this often the setter, close to the net, plays it over itself

# style dimensions by TeamSport.kind; each is a share in [0, 1] (see the *_action docstrings)
STYLES = {
    "soccer": ("pressing", "directness", "shooting_range", "width", "line_height", "dribbling"),
    "volleyball": ("serve_power", "risk", "attack_power", "defense_depth"),
    "basketball": ("three_point", "pace", "passing", "def_pressure", "crash_boards"),
}


def idle_action(sp: TeamSport):
    return jnp.zeros((sp.n, te.ACT_DIM)).at[:, 3].set(-1.0)


def random_action(sp: TeamSport, key):
    return jax.random.uniform(key, (sp.n, te.ACT_DIM), minval=-1.0, maxval=1.0)


def team_action(sp: TeamSport, st: te.State, team: int, key, style=None):
    """(N, ACT_DIM) actions for `team`'s players; style: (len(STYLES[sp.kind]),) in [0, 1], or None."""
    if sp.kind == "soccer":
        return soccer_action(sp, st, team, key, style)
    if sp.kind == "basketball":
        return basketball_action(sp, st, team, key, style)
    return volleyball_action(sp, st, team, key, style)


def _styler(sp: TeamSport, style):
    """S(name, lo, mid, hi): the style value mapped piecewise-linearly 0 -> lo, 0.5 -> mid,
    1 -> hi; just mid (the original constant) without a style."""
    names = STYLES[sp.kind]

    def S(name, lo, mid, hi):
        if style is None:
            return mid
        return jnp.interp(style[names.index(name)], jnp.array([0.0, 0.5, 1.0]), jnp.array([lo, mid, hi]))
    return S


def _steer(sp: TeamSport, targets, pos, style, active, d_ball):
    """Desired velocity toward the targets. Styled teams: players not `active` (on the ball,
    or racing for it) stand still within DEADBAND of their spot and jog when the ball is far."""
    off = targets - pos
    des = off * 3.0 / sp.p_vmax
    if style is None:
        return des
    d = jnp.linalg.norm(off, axis=1, keepdims=True)
    slack = jnp.where(active[:, None], 0.0, DEADBAND[sp.kind])
    des = des * jnp.maximum(d - slack, 0.0) / (d + 1e-9)
    cap = jnp.where(active, 1.0, jnp.interp(d_ball, jnp.array([6.0, 12.0]), jnp.array([1.0, JOG])))
    n = jnp.linalg.norm(des, axis=1)
    return des * jnp.minimum(1.0, cap / (n + 1e-9))[:, None]


def _enc(x, lo, hi):
    """Value in [lo, hi] -> action in [-1, 1]."""
    return jnp.clip(2.0 * (x - lo) / (hi - lo) - 1.0, -1.0, 1.0)


def _unit(v):
    return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _seg_dist(a, b, pts):
    """Distance from each of pts (K, 2) to the segment a -> b."""
    ab = b - a
    t = jnp.clip(jnp.dot(pts - a, ab) / (jnp.dot(ab, ab) + 1e-9), 0.0, 1.0)
    return jnp.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def _frame(sp: TeamSport, st: te.State, team: int):
    m = te.M[team]
    f2, f3 = jnp.array([m, m]), jnp.array([m, m, 1.0])
    mine = jnp.arange(team * sp.n, team * sp.n + sp.n)
    opp = jnp.arange((1 - team) * sp.n, (1 - team) * sp.n + sp.n)
    return st.p_pos * f2, st.p_vel * f2, st.ball_pos * f3, st.ball_vel * f3, mine, opp


def _kick(a, speed, elev_deg, d, vmin, vmax, emin, emax):
    """Write launch speed, elevation and direction into an action vector."""
    d = _unit(d)
    return a.at[4].set(_enc(speed, vmin, vmax)).at[5].set(_enc(elev_deg, emin, emax)).at[6].set(d[0]).at[7].set(d[1])


# ---------------------------------------------------------------------------
# soccer

def soccer_action(sp: TeamSport, st: te.State, team: int, key, style=None):
    """Roles each decision: the outfield player who reaches the ball first presses it; the
    other outfield player supports (attacking: wide and ahead of the ball; defending: marks the
    most dangerous opponent goal-side); the keeper (3v3) guards the line between ball and goal.
    On the ball: shoot if in range with an open lane, pass to the open teammate when pressed or
    when a teammate is clearly better placed, else dribble with small touches away from
    pressure.

    Style (0 / 1):
      pressing        sit off: the presser jogs and only engages in its own half, rarely tackles /
                      chase everywhere, tackle often, the supporter doubles up on the ball
      directness      only safe passes, sideways is fine / forward passes into tight lanes, early
      shooting_range  shoot only from close in with a clear lane / from 18 m through traffic
      width           support narrow, near the ball / hug the touchline
      line_height     deep: mark loosely goal-side, keeper on the line / tight marking, sweeper keeper
      dribbling       pass as soon as anyone is near / carry it with longer touches until challenged"""
    N = sp.n
    S = _styler(sp, style)
    pos, vel, ball, bvel, mine, opp = _frame(sp, st, team)
    keeper = te.keeper_mask(sp)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    goal_them, goal_us = jnp.array([sp.half, 0.0]), jnp.array([-sp.half, 0.0])
    in_box = lambda q: (q[..., 0] <= -sp.half + sp.box_x) & (jnp.abs(q[..., 1]) <= sp.box_y)
    hs, ar, hand = te.scale(st.body), te.arm(st.body), st.body[:, 2]

    # who gets to the free ball first (keepers only inside their own area)
    traj = jnp.concatenate([ball[None], te.fly(sp, ball, bvel, 40, PLAN_DT)])
    ts = jnp.arange(traj.shape[0]) * PLAN_DT
    vmax = sp.p_vmax * st.body[:, 6] * jnp.where(st.p_recover > 0, sp.tackle_speed, 1.0)
    gap = jnp.linalg.norm(traj[None, :, :2] - pos[:, None], axis=-1) - 0.5
    ok = (gap <= vmax[:, None] * ts[None]) & (traj[None, :, 2] < 1.6)
    k_int = jnp.argmax(ok, axis=1)
    t_int = jnp.where(ok.any(1), ts[k_int], ts[-1] + gap[:, -1] / vmax)
    p_int = traj[k_int, :2]
    own_frame_int = jnp.where((jnp.arange(2 * N) // N == team)[:, None], p_int, -p_int)
    t_int = jnp.where(keeper & ~in_box(own_frame_int), t_int + 5.0, t_int)
    held = st.holder >= 0
    hold_team = jnp.clip(st.holder, 0) // N
    t_opp = t_int[opp].min()
    attack = jnp.where(held, hold_team == team, t_int[mine].min() <= t_opp)
    carrier = opp[jnp.argmin(t_int[opp])]

    out_t = jnp.where(keeper[mine], 1e3, t_int[mine])
    pj = jnp.argmin(out_t)                       # presser (index within the team)
    pm = mine[pj]
    me = pos[pm]
    hd = jnp.linalg.norm(ball[:2] - me)
    d_opp = jnp.linalg.norm(pos[opp] - ball[:2], axis=1)
    near_opp = pos[opp][jnp.argmin(d_opp)]
    pressure = d_opp.min() < S("dribbling", 4.5, 3.0, 1.5 if style is None else 1.0)
    opp_reach = jnp.where(keeper[opp], 1.0, 0.45)

    # shot: the most open aim point across the goal mouth
    ys = jnp.linspace(-1.0, 1.0, 5) * (sp.goal_w / 2 - 0.3)
    aims = jnp.stack([jnp.full(5, sp.half + 0.3), ys], 1)
    lane = jax.vmap(lambda t: (_seg_dist(ball[:2], t, pos[opp]) - opp_reach).min())(aims)
    bi = jnp.argmax(lane - 0.05 * jnp.abs(ys))
    d_goal = jnp.linalg.norm(goal_them - ball[:2])
    r0, l0 = (12.0, 0.3) if sp.keeper else (6.0, 0.45)
    shoot_range = S("shooting_range", 0.6 * r0, r0, 1.5 * r0)
    shoot = ((d_goal < shoot_range) & (lane[bi] > S("shooting_range", l0 + 0.2, l0, l0 - 0.1))) | (d_goal < 2.5)
    v_shot = 24.0 if sp.keeper else 18.0
    z_aim = 0.35 * sp.goal_h
    d_shot = jnp.linalg.norm(aims[bi] - ball[:2])
    tf = d_shot / v_shot
    e_shot = jnp.rad2deg(jnp.arctan2(z_aim - ball[2] + 0.5 * G * tf**2 * 1.1, d_shot))

    # pass: the open, well-placed teammate with a clear lane
    recv = pos[mine] + vel[mine] * 0.5
    d_pass = jnp.linalg.norm(recv - ball[:2], axis=1)
    run_v = jnp.linalg.norm(vel[pm])
    run_u = vel[pm] / (run_v + 1e-9)
    behind_run = jnp.maximum(-(_unit(recv - ball[:2]) @ run_u), 0.0) * jnp.clip(run_v / 5.0, 0.0, 1.0)
    lane_p = jax.vmap(lambda r: (_seg_dist(ball[:2], r, pos[opp]) - 0.5).min())(recv)
    lane_ok = lane_p > S("directness", 0.7, 0.4, 0.2) + 0.05 * d_pass
    open_r = jnp.linalg.norm(recv[:, None] - pos[opp][None], axis=-1).min(1)
    value = (S("directness", 0.0, 0.3, 0.7) * (recv[:, 0] - ball[0]) + jnp.minimum(open_r, 5.0) - jnp.where(lane_ok, 0.0, 3.0)
             - jnp.where(d_pass < 3.0, 3.0, 0.0) - jnp.where(recv[:, 0] < -sp.half + 6.0, 4.0, 0.0)
             - jnp.where((jnp.arange(N) == pj) | keeper[mine], 100.0, 0.0) - BACK_PASS * behind_run)
    bj = jnp.argmax(value)
    advanced = (recv[bj, 0] > ball[0] + S("directness", 6.0, 3.0, 1.5)) & (open_r[bj] > 3.0)
    kickoff = st.last_touch < 0                  # the kick-off goes to a teammate
    do_pass = (value[bj] > 0.0) & (pressure | advanced | kickoff | jax.random.bernoulli(k1, 0.05)) & ~shoot
    chip = do_pass & ~lane_ok[bj]
    v_pass = jnp.clip(4.0 + 0.9 * d_pass[bj], 6.0, 16.0)
    v_chip = jnp.clip(jnp.sqrt(G * d_pass[bj] / jnp.sin(jnp.deg2rad(2 * 35.0))) * 1.1, 6.0, 20.0)

    # dribble: toward goal, bending away from the nearest opponent and the boards
    away = _unit(ball[:2] - near_opp) * jnp.clip((3.0 - d_opp.min()) / 3.0, 0.0, 1.0) * 1.2
    board = jnp.array([0.0, -jnp.sign(ball[1]) * jnp.clip((jnp.abs(ball[1]) - (sp.hw - 1.5)) / 1.5, 0.0, 1.0)])
    d_drib = _unit(_unit(goal_them - ball[:2]) + away + 1.5 * board)
    v_drib = jnp.clip(jnp.linalg.norm(vel[pm]) + S("dribbling", 1.2, 1.8, 2.6), 3.0, 7.0)

    kdir = jnp.where(shoot, aims[bi] - ball[:2], jnp.where(do_pass, recv[bj] - ball[:2], d_drib))
    # near our own goal, only ever play it upfield
    near_own = jnp.linalg.norm(ball[:2] - goal_us) < 4.0
    kdir = jnp.where(near_own & (_unit(kdir)[0] < 0.5), jnp.array([1.0, jnp.sign(ball[1] + 1e-3)]), kdir)
    if style is not None:
        # a touch with an opponent closing in is rushed (a dribbler loses control), and a shot through
        # a narrow lane has to be bent round a body: both are struck less accurately
        rush = jnp.clip((1.5 - d_opp.min()) / 1.0, 0.0, 1.0)
        tight = jnp.clip((l0 + 0.2 - lane[bi]) / 0.4, 0.0, 1.0)
        # ... and a shot from further out than 8 m is struck less cleanly the further it is; a longer
        # dribbling touch is less controlled
        heavy = jnp.maximum(S("dribbling", 1.2, 1.8, 2.6) - 1.2, 0.0) / 1.4
        sig = jnp.deg2rad(RUSH_DEG * rush * ~do_pass + jnp.where(shoot, TRAFFIC_DEG * tight
                                                      + LONG_DEG * jnp.maximum(d_shot - 8.0, 0.0) / 6.0,
                                                      jnp.where(do_pass, 0.0, HEAVY_DEG * heavy)))
        ang = sig * jax.random.normal(k3)
        kdir = jnp.array([jnp.cos(ang) * kdir[0] - jnp.sin(ang) * kdir[1], jnp.sin(ang) * kdir[0] + jnp.cos(ang) * kdir[1]])
    kspeed = jnp.where(shoot, v_shot, jnp.where(chip, v_chip, jnp.where(do_pass, v_pass, v_drib)))
    kelev = jnp.where(shoot, jnp.clip(e_shot, 0.0, 30.0), jnp.where(chip, 35.0, 0.0))
    # running one way with the ball wanted the other: first a touch across the body to turn with it
    # (a first-time lay-off or backheel only now and then, under pressure; a shot is snapped off anyway)
    layoff = pressure & do_pass & jax.random.bernoulli(k4, LAYOFF_P)
    turn = (run_v > TURN_RUN) & (jnp.dot(run_u, _unit(kdir)) < 0.0) & ~kickoff & ~layoff & ~shoot
    side = jnp.where(run_u[0] * kdir[1] - run_u[1] * kdir[0] >= 0.0, 1.0, -1.0)
    ta = side * jnp.deg2rad(TURN_DEG)
    kdir = jnp.where(turn, jnp.array([jnp.cos(ta) * run_u[0] - jnp.sin(ta) * run_u[1],
                                      jnp.sin(ta) * run_u[0] + jnp.cos(ta) * run_u[1]]), kdir)
    kspeed = jnp.where(turn, jnp.clip(run_v + 0.5, 2.5, 6.0), kspeed)
    kelev = jnp.where(turn, 0.0, kelev)
    vmin, vmax_t, emin, emax = te.touch_range(sp, ball[2], st.p_z[pm] > 0.05)
    a_press = _kick(jnp.zeros(te.ACT_DIM), jnp.minimum(kspeed, vmax_t), kelev, kdir, vmin, vmax_t, emin, emax)
    # approach from behind the ball along the kick direction, with the ball on the kicking foot
    ku = _unit(kdir)
    behind = ball[:2] - ku * 0.35 + bvel[:2] * 0.08 + 0.15 * hand[pm] * jnp.array([-ku[1], ku[0]])
    p_target = jnp.where(hd > 1.5, p_int[pm] - _unit(goal_them - p_int[pm]) * 0.4, behind)
    # defending: come at the ball from the goal side
    p_target = jnp.where(attack, p_target, jnp.where(hd > 1.5, p_int[pm] + _unit(goal_us - p_int[pm]) * 0.3,
                                                      ball[:2] + _unit(goal_us - ball[:2]) * 0.55))
    sit_off = jnp.array(False)
    if style is not None:
        # a low press only engages in its own half: further up it holds off, goal-side
        sit_off = ~attack & (ball[0] > S("pressing", -4.0, sp.half, sp.half)) & (hd > 1.5)
        p_target = jnp.where(sit_off, ball[:2] + _unit(goal_us - ball[:2]) * 3.0, p_target)
    can_kick = (hd < sp.reach_r * 0.95 + 0.95 * ar[pm]) & (ball[2] < 1.7 + sp.reach_z * (hs[pm] - 1.0)) & ~held
    # styled defenders tackle a dribbler who has the ball close instead of poking at it (a lunge wins a
    # shielded ball twice as often, and a miss leaves the tackler on the floor)
    tackle = (~attack & (~can_kick if style is None else True) & (hd < sp.tackle_r * 0.9) & (ball[2] < 0.4) & (st.p_recover[pm] <= 0)
              & (jnp.linalg.norm(pos[carrier] - ball[:2]) < 1.0) & jax.random.bernoulli(k2, S("pressing", 0.1, 0.3, 0.6))
              & ~sit_off)
    a_press = a_press.at[3].set(jnp.where(can_kick & ~tackle, 1.0, -1.0)).at[2].set(jnp.where(tackle, 1.0, -1.0))
    a_press = jnp.where(tackle, a_press.at[4].set(_enc(8.0, vmin, te.TACKLE_VMAX)), a_press)

    # supporting: wide and ahead of the ball, or at the far post near goal
    sy = -jnp.where(ball[1] >= 0, 1.0, -1.0)
    s_att = jnp.where(ball[0] > sp.half - 6.0, jnp.array([sp.half - 2.5, 1.8 * sy]),
                      jnp.array([jnp.clip(ball[0] + 4.0, -sp.half + 2.0, sp.half - 2.5),
                                 sy * sp.hw * S("width", 0.15, 0.45, 0.8)]))
    s_att = jnp.where(held & attack, jnp.array([-sp.half + 6.0, sy * sp.hw * 0.5]), s_att)
    # marking: goal-side of the most dangerous opponent who isn't on the ball
    danger = jnp.linalg.norm(pos[opp] - goal_us, axis=1) + jnp.where(opp == carrier, 100.0, 0.0) \
        + jnp.where(keeper[opp], 200.0, 0.0)
    mark = pos[opp][jnp.argmin(danger)]
    s_def = mark + _unit(goal_us - mark) * S("line_height", 3.0, 1.5, 0.6)
    if not sp.keeper:
        # no keeper: the second defender drops back to cover the goal instead of marking
        d_us = jnp.linalg.norm(ball[:2] - goal_us)
        s_def = goal_us + _unit(ball[:2] - goal_us) * jnp.clip(0.35 * d_us, 1.2, 3.0)
    if style is not None:
        # a high press sends the supporter at the ball too, leaving its man
        dbl = jnp.clip(2.0 * style[STYLES["soccer"].index("pressing")] - 1.0, 0.0, 1.0)
        s_def = s_def + dbl * (ball[:2] + _unit(goal_us - ball[:2]) * 1.0 - s_def)
    s_target = jnp.where(attack, s_att, s_def)

    # keeper: on the ball-goal line; to where a shot will cross the line; claims balls in the area
    a_keep = jnp.zeros(te.ACT_DIM)
    k_target = jnp.zeros(2)
    if sp.keeper:
        km = mine[0]
        kme = pos[km]
        kf = S("line_height", 0.5, 1.0, 1.8)
        guard = goal_us + _unit(ball[:2] - goal_us) * jnp.clip(0.1 * kf * jnp.linalg.norm(ball[:2] - goal_us),
                                                               0.7 * kf, 2.0 * kf)
        guard = guard.at[1].set(jnp.clip(guard[1], -(sp.goal_w / 2 + 0.2), sp.goal_w / 2 + 0.2))
        t_line = (ball[0] + sp.half) / jnp.maximum(-bvel[0], 1e-3)
        y_line = ball[1] + bvel[1] * t_line
        # styled keepers set themselves for a shot from anywhere in their half, so a long one is easier to save
        threat = ((bvel[0] < -3.0) & (jnp.abs(y_line) < sp.goal_w / 2 + 1.0)
                  & (ball[0] < (-sp.half + 12.0 if style is None else 0.0)))
        k_target = jnp.where(threat, jnp.array([-sp.half + 0.7, jnp.clip(y_line, -(sp.goal_w / 2 + 0.3),
                                                                          sp.goal_w / 2 + 0.3)]), guard)
        claim = in_box(p_int[km]) & (t_int[km] < t_opp + 0.2) & ~held
        k_target = jnp.where(claim, p_int[km], k_target)
        holding = st.holder == km
        k_target = jnp.where(holding, jnp.array([-sp.half + 2.5, 0.0]), k_target)
        d_catch = jnp.linalg.norm(ball - jnp.array([kme[0], kme[1], 1.0 * hs[km] + st.p_z[km]]))
        catchable = in_box(kme) & in_box(ball[:2]) & (d_catch < sp.catch_r * 0.95 + 0.95 * ar[km]) & ~held
        # distribute: throw to the most open outfield teammate
        vt = jnp.clip(3.0 + 0.9 * d_pass[bj], 6.0, sp.throw_vmax)
        release = holding & (st.hold_t > 0.9)
        a_keep = _kick(a_keep, vt, 8.0, recv[bj] - ball[:2], 2.0, sp.throw_vmax, -10.0, 45.0)
        # a ball at the keeper's feet outside the hands' rules: clear it wide
        a_keep = jnp.where(holding, a_keep, _kick(a_keep, 16.0, 20.0, jnp.array([1.0, -0.6 * jnp.sign(kme[1] + 1e-3)]),
                                                     vmin, vmax_t, emin, emax))
        a_keep = a_keep.at[3].set(jnp.where(release | catchable, 1.0, -1.0))

    # assemble: presser / supporter / keeper
    j = jnp.arange(N)
    targets = jnp.where((j == pj)[:, None], p_target[None], s_target[None])
    if sp.keeper:
        targets = targets.at[0].set(k_target)
    lim = jnp.array([sp.half - sp.p_r, sp.hw - sp.p_r])
    targets = jnp.clip(targets, -lim, lim)
    des = _steer(sp, targets, pos[mine], style, (j == pj) | keeper[mine], jnp.linalg.norm(pos[mine] - ball[:2], axis=1))
    if style is not None:
        # a low press jogs at the ball when it doesn't have it
        cap = jnp.where((j == pj) & ~attack, S("pressing", JOG, 1.0, 1.0), 1.0)
        # running with the ball at your feet is slower than running without it
        cap = jnp.where((j == pj) & attack & (hd < 1.5), CARRY_V, cap)
        des = des * jnp.minimum(1.0, cap / (jnp.linalg.norm(des, axis=1) + 1e-9))[:, None]
    acts = jnp.where((j == pj)[:, None], a_press[None], jnp.zeros(te.ACT_DIM).at[3].set(-1.0)[None])
    if sp.keeper:
        acts = acts.at[0].set(a_keep)
    acts = acts.at[:, 0].set(des[:, 0]).at[:, 1].set(des[:, 1])
    return jnp.where(st.phase == te.PLAY, acts, idle_action(sp).at[:, 0:2].set(des))


# ---------------------------------------------------------------------------
# beach volleyball

def _plan(sp: TeamSport, contact, d, target_dist, h_t, speeds, elevs, cross, w_speed=0.0, apex=None):
    """Pick (speed, elevation) from the grid so the ball, sent from `contact` along d, comes
    down through height h_t closest to target_dist away. cross: it must clear the net (+x);
    otherwise it must stay on our side. w_speed favours faster shots, apex a peak height.
    Returns (speed, elev_deg, feasible)."""
    S, E = jnp.meshgrid(speeds, elevs, indexing="ij")
    S, E = S.ravel(), E.ravel()
    er = jnp.deg2rad(E)
    vel = jnp.stack([S * jnp.cos(er) * d[0], S * jnp.cos(er) * d[1], S * jnp.sin(er)], 1)
    traj = jax.vmap(lambda v: te.fly(sp, contact, v, 70, PLAN_DT))(vel)          # (C, K, 3)
    z = traj[..., 2]
    z_prev = jnp.concatenate([jnp.full((z.shape[0], 1), contact[2]), z[:, :-1]], 1)
    down = (z <= h_t) & (z_prev > h_t)
    k = jnp.argmax(down, axis=1)
    ok = down.any(1)
    land = traj[jnp.arange(z.shape[0]), k, :2]
    dist = (land - contact[:2]) @ d
    x = traj[..., 0]
    before = jnp.arange(x.shape[1])[None] <= k[:, None]
    if cross:
        kx = jnp.argmax(x > 0, axis=1)
        zc = z[jnp.arange(z.shape[0]), kx]
        legal = ((x > 0) & before).any(1) & (zc > sp.net_h + sp.ball_r + 0.12)
    else:
        legal = ~((x > -0.4) & before).any(1)
    cost = jnp.abs(dist - target_dist) + jnp.where(ok & legal, 0.0, 100.0) - w_speed * S
    if apex is not None:
        cost = cost + 0.5 * jnp.abs(z.max(1) - apex)
    b = jnp.argmin(cost)
    return S[b], E[b], ok[b] & legal[b] & (jnp.abs(dist[b] - target_dist) < 1.5)


def _descent(traj, ts, h, x_max=0.0):
    """First time/place the path comes down through height h on our side (x < x_max)."""
    z = traj[:, 2]
    z_prev = jnp.concatenate([z[:1] + 1.0, z[:-1]])
    hit = (z <= h) & (z_prev > h) & (traj[:, 0] < x_max)
    k = jnp.argmax(hit)
    return hit.any(), ts[k], traj[k, :2]


def volleyball_action(sp: TeamSport, st: te.State, team: int, key, style=None):
    """Pass -> set -> attack, with roles by who is free: whoever is closer to where the ball
    comes down receives, the partner sets from ~1.5 m off the net, the passer approaches and
    jumps to attack the open part of the court. Defending, the player nearer the net blocks
    (jumping when the opposing attacker jumps) and the other defends deep. The server mixes
    float and jump serves (each with its own toss) at random deep targets. Balls heading
    clearly out are left.

    Style (0 / 1):
      serve_power    mostly soft float serves / mostly jump serves, struck harder (more errors)
      risk           aim well inside the lines / at the lines (serves and attacks)
      attack_power   mostly placed shots and tips into the open court / spike as hard as possible
      defense_depth  the back defender plays up (short balls) / deep on the end line (hard hits)"""
    N = sp.n
    S = _styler(sp, style)
    pos, vel, ball, bvel, mine, opp = _frame(sp, st, team)
    hs, ar, hand = te.scale(st.body), te.arm(st.body), st.body[:, 2]
    team_of = lambda i: jnp.clip(i, 0) // N
    lt = st.last_touch
    ours_last = (lt >= 0) & (team_of(lt) == team)
    touches = jnp.where(ours_last, st.touches, 0)
    live = st.phase == te.PLAY
    traj = jnp.concatenate([ball[None], te.fly(sp, ball, bvel, 70, PLAN_DT)])
    ts = jnp.arange(traj.shape[0]) * PLAN_DT
    m = te.M[team]
    land = st.pred[:2] * m
    coming = live & ((ball[0] < 0) | ((bvel[0] < 0) & (land[0] < 0))) & (touches < 3)
    out = (jnp.abs(land[0]) > sp.half + 0.3) | (jnp.abs(land[1]) > sp.hw + 0.3)
    leave = (touches == 0) & out & (bvel[0] < 0)

    # where each kind of contact will happen
    has_r, t_r, p_r = _descent(traj, ts, 1.1, -0.3)          # pass at waist height
    p_r = jnp.where(has_r, p_r, land)
    has_s, t_s, p_s = _descent(traj, ts, 2.4, -0.3)          # set at the forehead
    set_spot = jnp.array([-1.6, jnp.clip(p_r[1] * 0.3, -1.5, 1.5)])
    # the set varies from point to point: tight to the net or off it, close to the setter or wide
    pv = jax.random.uniform(jax.random.fold_in(jax.random.PRNGKey(team + 4), st.point_idx), (3,))
    att_y = jnp.clip(set_spot[1] + jnp.where(set_spot[1] >= 0, -1.0, 1.0) * (SET_WIDE[0] + (SET_WIDE[1] - SET_WIDE[0]) * pv[1]),
                     -2.8, 2.8)

    # roles
    j = jnp.arange(N)
    me = pos[mine]
    d_r = jnp.linalg.norm(me - p_r, axis=1)
    last_local = jnp.where(ours_last, lt - team * N, -1)
    receiver = jnp.argmin(d_r)
    other = lambda i: (i + 1) % N
    after_block = st.block_last & ours_last
    toucher = jnp.where(touches == 0, receiver,
                        jnp.where(after_block, jnp.argmin(jnp.linalg.norm(me - p_s, axis=1)), other(last_local)))
    toucher = jnp.clip(toucher, 0, N - 1)
    tm = mine[toucher]
    # the attacker (the passer, who attacks the 3rd touch) at the top of its own reach in the jump
    attacker = mine[jnp.where(touches == 1, other(toucher), toucher)]
    attack_z = ATTACK_Z + sp.reach_z * (hs[attacker] - 1.0) + ar[attacker]
    has_a, t_a, p_a = _descent(traj, ts, attack_z, 0.1)
    # the clearly taller player blocks, else the one nearer the net
    h_mine = st.body[mine, 0]
    blocker = jnp.where(h_mine.max() - h_mine.min() > 0.03, jnp.argmax(h_mine), jnp.argmax(me[:, 0]))

    # the toucher's shot, planned from the current ball position (it only fires in reach)
    k1, k2, k3 = jax.random.split(key, 3)
    airborne = st.p_z[tm] > 0.05
    vmin, vmax, emin, emax = te.touch_range(sp, ball[2], airborne)
    # 1st: high pass to the set spot; 2nd: set to the attack spot; 3rd: spike at the open area
    att_spot = jnp.array([SET_OFF[0] + (SET_OFF[1] - SET_OFF[0]) * pv[0], att_y])
    tgt = jnp.where(touches == 0, set_spot, att_spot)
    d12 = tgt - ball[:2]
    dir12 = _unit(d12)
    sp12, el12, ok12 = _plan(sp, ball, dir12, jnp.linalg.norm(d12), jnp.where(touches == 0, 2.4, attack_z),
                             jnp.linspace(vmin, jnp.minimum(vmax, 15.0), 14), jnp.linspace(50.0, 86.0, 10), False,
                             apex=jnp.where(touches == 0, 4.5, 4.8))
    cands = jnp.array([[2.5, -2.8], [2.5, 2.8], [5.0, -3.0], [5.0, 3.0], [7.0, -2.5], [7.0, 2.5], [6.0, 0.0]])
    if style is not None:
        # risk: wider, and the deep spots deeper
        cands = cands * jnp.array([1.0, S("risk", 0.75, 1.0, 1.2)]) \
            + jnp.where(cands[:, :1] > 5.5, S("risk", -0.8, 0.0, 0.6), 0.0) * jnp.array([1.0, 0.0])
    spread = jnp.linalg.norm(cands[:, None] - pos[opp][None], axis=-1).min(1)
    spread = spread + READ_ERR * jax.random.uniform(k1, (cands.shape[0],))
    # a spike goes hard at the most open deep spot, or failing that the most open spot (placed
    # shots and tips use the short ones)
    spike_plan = lambda at: _plan(sp, ball, _unit(at - ball[:2]), jnp.linalg.norm(at - ball[:2]), sp.ball_r,
                                  jnp.linspace(S("attack_power", 0.3, 0.45, 0.55), 0.97, 6) * vmax,
                                  jnp.linspace(-45.0, 25.0, 15), True, w_speed=S("attack_power", *SPIKE_W))
    at_a = cands[jnp.argmax(spread)]
    at_d = cands[jnp.argmax(spread - jnp.where(cands[:, 0] < 5.0, 100.0, 0.0))]
    sa, ea, oka = spike_plan(at_a)
    sd_, ed, okd = spike_plan(at_d)
    sp3, el3, ok3 = jnp.where(okd, sd_, sa), jnp.where(okd, ed, ea), oka | okd
    dir3 = _unit(jnp.where(okd, at_d, at_a) - ball[:2])
    # a soft shot into the open spot (a tip, a placed shot, an attack on two)
    sp5, el5, ok5 = _plan(sp, ball, _unit(at_a - ball[:2]), jnp.linalg.norm(at_a - ball[:2]), sp.ball_r,
                          jnp.linspace(vmin, jnp.minimum(vmax, 12.0), 10), jnp.linspace(15.0, 60.0, 8), True)
    # now and then the setter, close to the net, plays it over itself
    on_two = (touches == 1) & (ball[0] > -2.5) & (pv[2] < ON_TWO) & ok5
    # no spike on: a high, deep shot over the block
    deep = jnp.array([6.5, jnp.clip(-ball[1], -2.5, 2.5)]) - ball[:2]
    sp4, el4, _ = _plan(sp, ball, _unit(deep), jnp.linalg.norm(deep), sp.ball_r,
                        jnp.linspace(vmin, jnp.minimum(vmax, 16.0), 12), jnp.linspace(25.0, 65.0, 8), True)
    third = touches == 2
    # a pass that cannot reach the set spot goes over instead on the 3rd touch only
    spike = third & ok3 & airborne
    if style is not None:
        # a soft attacker (chosen once per point) places a shot over the block into the open spot
        tip_p = jnp.clip(0.8 * (1.0 - 2.0 * style[STYLES["volleyball"].index("attack_power")]), 0.0, 1.0)
        tip = jax.random.bernoulli(jax.random.fold_in(jax.random.PRNGKey(team + 2), st.point_idx), tip_p)
        tip = third & tip & ok5
        spike = spike & ~tip
        sp4, el4 = jnp.where(tip, sp5, sp4), jnp.where(tip, el5, el4)
        deep = jnp.where(tip, at_a - ball[:2], deep)
    t_speed = jnp.where(on_two, sp5, jnp.where(third, jnp.where(spike, sp3, sp4), sp12))
    t_elev = jnp.where(on_two, el5, jnp.where(third, jnp.where(spike, el3, el4), el12))
    t_dir = jnp.where(on_two, _unit(at_a - ball[:2]), jnp.where(third, jnp.where(spike, dir3, _unit(deep)), dir12))
    a_touch = _kick(jnp.zeros(te.ACT_DIM), t_speed, t_elev, t_dir, vmin, vmax, emin, emax)
    centre = jnp.array([pos[tm, 0], pos[tm, 1], sp.reach_z * hs[tm] + st.p_z[tm]])
    to_ball = ball - centre
    dist = jnp.linalg.norm(to_ball)
    leaving = jnp.dot(to_ball, bvel - jnp.array([vel[tm, 0], vel[tm, 1], st.p_vz[tm]])) > 0
    # attack at full stretch near the top of the jump (not as soon as the ball is anywhere in reach;
    # falling into reach before the next decision counts: the hand is ready for it)
    stretch = (touches == 2) & airborne
    in_reach = ~stretch & ((dist < 0.8 * sp.reach_r + 0.8 * ar[tm]) | ((dist < sp.reach_r + ar[tm]) & leaving))
    in_reach = in_reach | (stretch & (dist < 0.97 * sp.reach_r + 0.97 * ar[tm] + jnp.maximum(-bvel[2], 0.0) * te.DECISION_DT)
                           & (ball[2] > attack_z - 0.45))
    # pass below the chest; set with the hands; attack from the jump unless the ball is dropping low
    height_ok = jnp.where(touches == 0, (ball[2] < 1.7) | (bvel[0] < -12.0),
                          jnp.where(touches == 1, ball[2] < 2.7, airborne | (ball[2] < 2.2)))
    fire = coming & ~leave & in_reach & height_ok & (ball[0] < sp.ball_r)
    a_touch = a_touch.at[3].set(jnp.where(fire, 1.0, -1.0))

    # movement targets
    approach = jnp.array([-3.2, att_y])
    # the attacker meets it on its hitting arm (right: -y)
    att_contact = jnp.where(has_a, p_a, att_spot) - jnp.array([0.1, 0.0]) + jnp.array([0.0, 0.12]) * hand[attacker]
    att_contact = att_contact.at[0].set(jnp.minimum(att_contact[0], -0.6))
    # attacker: wait at the approach spot while the ball is passed and set, then run in and jump
    set_flying = ours_last & (touches == 2)
    a_target = jnp.where(set_flying, att_contact, approach)
    # (taking off where the run-up's carry drifts it under the ball by the top of the jump)
    drift = me + vel[mine] * te.JUMP_CARRY * (sp.jump_v / G)
    jump_now = set_flying & has_a & (t_a < sp.jump_v / G + 0.02) & (jnp.linalg.norm(drift - att_contact, axis=1) < 0.3)
    rcv_target = jnp.where(touches == 0, p_r - jnp.array([0.25, 0.0]),
                           jnp.where(touches == 1, jnp.where(has_s, p_s, set_spot) - jnp.array([0.2, 0.0]), a_target))
    # defending
    opp_side = (ball[0] > 0) & ~ours_last
    opp_touch = jnp.where((lt >= 0) & ~ours_last, st.touches, 0)
    block_y = jnp.clip(jnp.where(opp_side, ball[1], 0.0), -3.2, 3.2)
    b_target = jnp.array([-0.5, block_y])
    opp_jump = ((st.p_z[opp] > 0.12) & (pos[opp][:, 0] < 1.8) & (pos[opp][:, 0] > -1.0)).any()
    block_jump = opp_side & (opp_touch == 2) & opp_jump
    depth = S("defense_depth", -4.0, -5.5, -7.0)
    d_target = jnp.array([depth, jnp.clip(-0.5 * block_y, -2.5, 2.5)])

    in_rally_mine = coming & ~leave
    targets = jnp.where((j == blocker)[:, None], b_target[None], d_target[None])
    # attack phase targets: toucher goes to the ball; partner of a passer sets up / of a setter approaches
    partner_target = jnp.where(touches == 0, set_spot, jnp.where(touches == 1, approach, att_contact))
    t_mine = jnp.where((j == toucher)[:, None], rcv_target[None], partner_target[None])
    # after the pass the passer (now the attacker) keeps approaching through the set
    t_mine = jnp.where(((touches == 2) & (j == toucher))[:, None], a_target[None], t_mine)
    targets = jnp.where(in_rally_mine, t_mine, targets)
    # serve receive: both back until the serve is struck
    srv_rcv = jnp.stack([jnp.array([depth, 2.0 - 4.0 * k / max(N - 1, 1)]) for k in range(N)])
    serving = st.kick_team == team
    targets = jnp.where((st.phase == te.SET) & ~serving, srv_rcv, targets)
    targets = targets.at[:, 0].set(jnp.minimum(targets[:, 0], -0.5))      # stay off the net
    des = _steer(sp, targets, me, style, (j == toucher) | (mine == attacker), jnp.zeros(N))
    # the attacker's approach is a timed run-up: to the take-off spot (short of the contact by what the
    # jump carries) just as it's time to jump, rather than easing into the contact spot
    t_up = sp.jump_v / G
    to = targets[toucher] - me[toucher]
    off = to - _unit(to) * te.JUMP_CARRY * t_up * jnp.linalg.norm(vel[tm])
    v_run = jnp.minimum(sp.p_vmax, jnp.linalg.norm(off) / jnp.maximum(t_a - t_up - 0.15, te.DECISION_DT))
    des = jnp.where((set_flying & has_a & (j == toucher))[:, None], (_unit(off) * v_run / sp.p_vmax)[None], des)
    jump = jnp.where(in_rally_mine, (j == toucher) & jump_now[toucher] & (touches == 2),
                     (j == blocker) & block_jump) & (me[:, 0] < -0.42)
    # don't drift into the net on a block jump
    des = jnp.where((jump & ~in_rally_mine)[:, None], 0.0, des)

    acts = jnp.where((j == toucher)[:, None] & in_rally_mine, a_touch[None], jnp.zeros(te.ACT_DIM).at[3].set(-1.0)[None])
    acts = acts.at[:, 0].set(des[:, 0]).at[:, 1].set(des[:, 1]).at[:, 2].set(jnp.where(jump, 1.0, -1.0))

    # serve: float or jump at a random deep target, chosen once per point
    kp = jax.random.fold_in(jax.random.PRNGKey(team), st.point_idx)
    kj, kx, ky = jax.random.split(kp, 3)
    jump_srv = jax.random.bernoulli(kj, S("serve_power", 0.1, 0.5, 0.9))
    sx = jax.random.uniform(kx, (), minval=4.0, maxval=S("risk", 6.2, 7.2, 7.8))
    y_max = S("risk", 2.4, 3.2, 3.75)
    sy = jax.random.uniform(ky, (), minval=-y_max, maxval=y_max)
    s = st.server - team * N
    s_ok = serving & (st.phase == te.SET)
    zs = sp.serve_z * hs[mine[jnp.clip(s, 0, N - 1)]] + st.p_z[mine[jnp.clip(s, 0, N - 1)]]
    jf = jnp.clip(st.p_z[mine[jnp.clip(s, 0, N - 1)]] / 0.3, 0.0, 1.0)
    svmax = sp.serve_vmax + (sp.serve_vmax_jump - sp.serve_vmax) * jf
    contact = ball.at[2].set(zs)
    sd = jnp.array([sx, sy]) - contact[:2]
    # without topspin a hard serve flies long: the fastest one that lands at the target
    v_srv, se, _ = _plan(sp, contact, _unit(sd), jnp.linalg.norm(sd), sp.ball_r,
                         jnp.linspace(sp.serve_vmin + 1.0, svmax * jnp.where(jump_srv, S("serve_power", 0.85, 0.95, 1.0),
                                                                             S("serve_power", 0.7, 0.8, 0.9)), 8),
                         jnp.linspace(sp.serve_elev_min, sp.serve_elev_max, 28), True, w_speed=S("serve_power", 0.0, 0.05, 0.2))
    a_srv = _kick(jnp.zeros(te.ACT_DIM), v_srv, se, sd, sp.serve_vmin, svmax, sp.serve_elev_min, sp.serve_elev_max)
    # a jump serve: toss high, then take off ~0.3 s before the ball comes down to the jumping hand
    zj = sp.serve_z * hs[mine[jnp.clip(s, 0, N - 1)]] + 0.55
    t_down = (bvel[2] + jnp.sqrt(jnp.maximum(bvel[2] ** 2 + 2 * G * (ball[2] - zj), 0.0))) / G
    take_off = jump_srv & (st.phase_t > te.TOSS_T + 0.1) & (jnp.abs(t_down - 0.3) < 0.03)
    a_srv = a_srv.at[2].set(jnp.where(take_off, 1.0, -1.0)).at[3].set(jnp.where(jump_srv, 1.0, -1.0))
    acts = jnp.where(s_ok & (j == s)[:, None], a_srv[None], acts)
    return acts


# ---------------------------------------------------------------------------
# basketball

def shot_speed(sp: TeamSport, contact, elev_deg):
    """Launch speed (the env's shooter allows for his own drift) that sends the ball down
    through the middle of the ring at this arc: the miss along the line to the rim, over a grid
    of speeds, interpolated where it turns from short to long. Returns (speed, feasible)."""
    basket = jnp.array([sp.basket_x, 0.0])
    to = basket - contact[:2]
    d = jnp.linalg.norm(to)
    u = to / (d + 1e-9)
    el = jnp.deg2rad(elev_deg)
    speeds = jnp.linspace(sp.shot_vmin, sp.shot_vmax, 33)

    def miss(s):
        v = s * jnp.array([jnp.cos(el) * u[0], jnp.cos(el) * u[1], jnp.sin(el)])
        traj = te.fly(sp, contact, v, 110, 0.015)
        z = traj[:, 2]
        z_prev = jnp.concatenate([contact[2:3], z[:-1]])
        down = (z <= sp.rim_z) & (z_prev > sp.rim_z)
        k = jnp.argmax(down)
        p0 = jnp.where(k > 0, traj[k - 1], contact)
        p1 = traj[k]
        fr = (p0[2] - sp.rim_z) / (p0[2] - p1[2] + 1e-9)
        xy = p0[:2] + fr * (p1[:2] - p0[:2])
        return jnp.where(down.any(), jnp.dot(xy - contact[:2], u) - d, -d - 10.0)

    m = jax.vmap(miss)(speeds)
    long = m > 0
    i = jnp.clip(jnp.argmax(long), 1, speeds.shape[0] - 1)
    s = speeds[i - 1] + (speeds[i] - speeds[i - 1]) * (-m[i - 1]) / (m[i] - m[i - 1] + 1e-9)
    ok = long.any() & ~long[0]
    return jnp.clip(s, sp.shot_vmin, sp.shot_vmax), ok


def shot_arc(sp: TeamSport, d):
    """Release angle (degrees) for a shot from d metres: steep for layups, ~50 deg from range."""
    return jnp.clip(64.0 - 2.2 * d, 48.0, 62.0)


# open, standing make rate by distance (scripted aim; measured with the env's shot noise)
_MAKE_D = jnp.array([0.6, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.0, 8.0, 10.0])
_MAKE_P = jnp.array([0.1, 0.71, 0.61, 0.53, 0.44, 0.38, 0.31, 0.29, 0.28, 0.2])
# spacing spots behind the arc: top, wings, corners
_SPOTS = jnp.array([[-3.6, 0.0], [-1.4, 5.0], [-1.4, -5.0], [2.6, 6.9], [2.6, -6.9]])


def make_chance(sp: TeamSport, d, pressure):
    """Expected make rate of a shot from d metres under this defender pressure."""
    return jnp.interp(d, _MAKE_D, _MAKE_P) / (1.0 + 1.2 * sp.shot_def * pressure)


def _throw(a, vel_world, own_v, vmin, vmax, emin, emax):
    """Write a throw into action slots 4..7 so the ball leaves with vel_world after the
    thrower's own velocity is added."""
    v = vel_world - own_v
    s = jnp.linalg.norm(v)
    elev = jnp.rad2deg(jnp.arcsin(jnp.clip(v[2] / (s + 1e-9), -1.0, 1.0)))
    return _kick(a, s, elev, v[:2], vmin, vmax, emin, emax)


def basketball_action(sp: TeamSport, st: te.State, team: int, key, style=None):
    """3x3 half court, everything in the world frame (both teams attack the one basket).

    With the ball: clear it behind the arc first when the rules ask (pass to a teammate who is
    out there and open, else dribble out); otherwise shoot a good look (expected points from
    distance, the arc and the nearest defender), kick it out to an open teammate with a
    clearly better shot, or drive at the rim away from the nearest defender. Shots are jump
    shots released near the top of the jump, layups close in; the shot clock forces a shot.
    Off the ball, teammates space out to the most spread spots behind the arc. On a shot two
    players crash the boards and one stays back; the first to reach a free ball goes for it.
    Defence is man-to-man (player k of each team guards the other team's player k): on the ball
    between the man and the basket, reaching for steals now and then and jumping to contest
    shots; off the ball sagging toward the basket and the ball, and the nearest helper steps
    in when a driver gets past his man.

    Style (0 / 1):
      three_point   passes up threes for drives and mid-range / hunts threes, even contested
      pace          early in the shot clock waits for a very good look / takes the first decent one
      passing       keeps it unless a pass is much better / swings it into tighter lanes
      def_pressure  sags off and rarely reaches / plays up tight and reaches for steals often
      crash_boards  everyone gets back on a shot / all three crash the offensive glass"""
    N = sp.n
    S = _styler(sp, style)
    pos, vel, pz = st.p_pos, st.p_vel, st.p_z
    ball, bvel = st.ball_pos, st.ball_vel
    mine = jnp.arange(team * N, team * N + N)
    opp = jnp.arange((1 - team) * N, (1 - team) * N + N)
    is_opp = jnp.arange(2 * N) // N != team
    basket = jnp.array([sp.basket_x, 0.0])
    j = jnp.arange(N)
    k_steal, k_pass = jax.random.split(key)
    live = st.phase == te.PLAY
    h = st.holder
    hc = jnp.clip(h, 0)
    we_hold = (h >= 0) & (hc // N == team)
    they_hold = (h >= 0) & (hc // N != team)
    free = h < 0
    attack = st.poss == team
    me_pos = pos[mine]
    hs, ar = te.scale(st.body), te.arm(st.body)

    # --- the free ball: who gets to it first (not a shot still going up or about to drop in)
    traj = jnp.concatenate([ball[None], te.fly(sp, ball, bvel, 40, PLAN_DT)])
    ts = jnp.arange(traj.shape[0]) * PLAN_DT
    gap = jnp.linalg.norm(traj[None, :, :2] - pos[:, None], axis=-1) - 0.45
    ok = ((gap <= sp.p_vmax * st.body[:, 6:7] * ts[None]) & (traj[None, :, 2] > 0.3)
          & (traj[None, :, 2] < 2.3 + sp.catch_top * (hs[:, None] - 1.0)))
    t_int = jnp.where(ok.any(1), ts[jnp.argmax(ok, axis=1)], 9.0)
    t_int = t_int + jnp.where(st.p_touch < sp.touch_cool, 9.0, 0.0)       # not the passer
    p_int = traj[jnp.argmax(ok, axis=1), :2]
    chaser = jnp.argmin(t_int[mine])
    chase_on = free & live & ~st.shot_live & ok[mine].any()
    rebounding = free & (st.shot_live | st.rim_hit)

    # --- offence: the handler's options
    me = pos[hc]
    d_rim = jnp.linalg.norm(basket - me)
    press = te.shot_pressure(sp, pos, pz, hc, is_opp)
    # a 2-pointer only with room to spare: the jump carries the shooter on a little
    two = lambda q: ~te.inside_arc(sp, q + 0.4 * _unit(basket - q))
    val = jnp.where(two(me), 2, 1)
    ev_shot = make_chance(sp, d_rim, press) * val
    if style is not None:
        # shot selection: threes look better (or worse), mid-range jumpers the other way
        tilt = lambda v, d: jnp.where(v == 2, S("three_point", -0.25, 0.0, 0.2),
                                      jnp.where(d < 2.0, 0.0, S("three_point", 0.1, 0.0, -0.15)))
        ev_shot = ev_shot + tilt(val, d_rim)
    clearing = st.clear & attack
    recv = me_pos + vel[mine] * 0.4
    d_pass = jnp.linalg.norm(recv - me, axis=1)
    lane = jax.vmap(lambda r: _seg_dist(me, r, pos[opp]).min())(recv)
    d_recv = jnp.linalg.norm(basket - recv, axis=1)
    open_r = jnp.linalg.norm(recv[:, None] - pos[opp][None], axis=-1).min(1)
    r_val = jnp.where(two(recv), 2, 1)
    r_ev = make_chance(sp, d_recv, jnp.clip((1.6 - open_r) / 1.0, 0.0, 1.0)) * r_val
    if style is not None:
        r_ev = r_ev + tilt(r_val, d_recv)
    can_pass = (lane > S("passing", 1.1, 0.8, 0.6)) & (d_pass > 2.0) & (d_pass < 9.0) & (mine != hc)
    p_score = jnp.where(can_pass, jnp.where(clearing, jnp.where(r_val == 2, open_r, -9.0), r_ev), -9.0)
    bj = jnp.argmax(p_score)
    sc = st.shot_clock
    airborne = pz[hc] > 0.02
    bar = jnp.where(d_rim < 2.0, 0.4, 0.56)
    if style is not None:
        # pace: the bar for a shot starts higher (patient) or lower (fast) and meets the default as the clock runs
        bar = bar + S("pace", 0.15, 0.0, -0.15) * jnp.clip(sc / sp.shot_clock, 0.0, 1.0)
    shoot = ~clearing & ((ev_shot > bar) | (sc < 1.8))
    shoot = shoot | airborne                       # a jump with the ball ends in a shot
    do_pass = ~shoot & jnp.where(clearing, p_score[bj] > 1.8,
                                 (p_score[bj] > jnp.maximum(ev_shot, 0.45) + S("passing", 0.35, 0.1, -0.1)) & (st.t > 0.5))

    # shot: jump, release near the top of the jump at the solved speed
    contact = jnp.array([me[0], me[1], pz[hc] + sp.shot_z * hs[hc]])
    el = shot_arc(sp, jnp.linalg.norm(basket - contact[:2]))
    s_shot, _ = shot_speed(sp, contact, el)
    a_shot = jnp.zeros(te.ACT_DIM).at[4].set(_enc(s_shot, sp.shot_vmin, sp.shot_vmax)) \
        .at[5].set(_enc(el, sp.shot_elev_min, sp.shot_elev_max))
    release = airborne & (st.p_vz[hc] < 0.6)
    a_shot = a_shot.at[2].set(jnp.where(airborne, -1.0, 1.0)).at[3].set(jnp.where(release, 1.0, -1.0))
    # pass: flat to the receiver's chest
    r = recv[bj]
    dp = jnp.linalg.norm(r - me)
    v_p = jnp.clip(4.0 + 1.1 * dp, 6.0, 13.0)
    e_p = 0.5 * jnp.arcsin(jnp.clip(G * dp / v_p**2, 0.0, 1.0))
    dirp = (r - me) / (dp + 1e-9)
    vw = v_p * jnp.array([jnp.cos(e_p) * dirp[0], jnp.cos(e_p) * dirp[1], jnp.sin(e_p)])
    a_pass = _throw(jnp.zeros(te.ACT_DIM), vw, jnp.append(vel[hc], 0.0), sp.touch_vmin, sp.touch_vmax_low,
                    sp.elev_min, sp.elev_max).at[3].set(0.25).at[2].set(-1.0)
    # drive: at the rim (or out past the arc to clear), bending away from the nearest defender
    d_def = jnp.linalg.norm(pos[opp] - me, axis=1)
    near = pos[opp][jnp.argmin(d_def)]
    away = _unit(me - near) * jnp.clip((1.6 - d_def.min()) / 1.6, 0.0, 1.0)
    out = _SPOTS[jnp.argmin(jnp.linalg.norm(_SPOTS - me, axis=1) - jnp.linalg.norm(_SPOTS - near, axis=1))]
    # layups from in front of the rim: under it, the ball can't drop through the ring
    front = me[0] < sp.basket_x - 0.3
    lay = jnp.where(front, basket + _unit(me - basket) * 1.2,
                    jnp.array([sp.basket_x - 1.2, jnp.sign(me[1] + 1e-3) * 0.8]))
    goal = jnp.where(clearing, out, lay)
    d_dir = _unit(_unit(goal - me) + 0.9 * away)
    if style is not None:
        # a defender square in the way: go round him (to the side he isn't on, else the strong hand),
        # rather than push him back in a straight line
        g = _unit(goal - me)
        rel = near - me
        lat = g[0] * rel[1] - g[1] * rel[0]                  # > 0: he is on the left of the line
        side = jnp.where(jnp.abs(lat) > 0.05, -jnp.sign(lat), jnp.where(st.body[hc, 2] < 0, 1.0, -1.0))
        in_way = (jnp.dot(rel, g) > 0) * jnp.clip((1.6 - d_def.min()) / 1.0, 0.0, 1.0)
        d_dir = _unit(d_dir + 1.2 * in_way * side * jnp.array([-g[1], g[0]]))
    stay = clearing & ~te.inside_arc(sp, me)       # cleared on the next substep
    a_drive = jnp.zeros(te.ACT_DIM).at[0].set(d_dir[0]).at[1].set(d_dir[1]).at[3].set(-0.25).at[2].set(-1.0)
    a_drive = jnp.where(stay, a_drive.at[0].set(0.0).at[1].set(0.0), a_drive)
    a_hand = jnp.where(shoot, a_shot, jnp.where(do_pass, a_pass, a_drive))

    # --- offence off the ball: the two most spread spots, by the cheapest assignment
    lead = jnp.where(we_hold, hc - team * N, chaser)
    o1, o2 = (lead + 1) % N, (lead + 2) % N
    ref = jnp.where(we_hold, me, ball[:2])
    NS = _SPOTS.shape[0]
    a_i, b_i = jnp.meshgrid(jnp.arange(NS), jnp.arange(NS), indexing="ij")
    a_i, b_i = a_i.ravel(), b_i.ravel()
    sa, sb = _SPOTS[a_i], _SPOTS[b_i]
    cost = (jnp.linalg.norm(me_pos[o1] - sa, axis=1) + jnp.linalg.norm(me_pos[o2] - sb, axis=1)
            - 2.0 * jnp.minimum(jnp.linalg.norm(sa - ref, axis=1), 5.0)
            - 2.0 * jnp.minimum(jnp.linalg.norm(sb - ref, axis=1), 5.0)
            - 1.0 * jnp.minimum(jnp.linalg.norm(sa - sb, axis=1), 7.0) + jnp.where(a_i == b_i, 100.0, 0.0))
    c = jnp.argmin(cost)
    off_t = jnp.where((j == o1)[:, None], _SPOTS[a_i[c]][None], _SPOTS[b_i[c]][None])
    off_t = jnp.where((j == lead)[:, None], me_pos, off_t)
    if style is not None:
        # a teammate driving: the one further from him cuts along the baseline to the far side of
        # the basket (a dump-off target); the other keeps the spacing
        driving = we_hold & ~st.bb_hold & ~clearing & (d_rim < 6.0)
        far_m = jnp.where(jnp.linalg.norm(me_pos[o1] - me) > jnp.linalg.norm(me_pos[o2] - me), o1, o2)
        cut = jnp.array([sp.basket_x - 0.7, -jnp.where(me[1] >= 0, 1.0, -1.0) * 2.3])
        off_t = jnp.where((driving & (j == far_m))[:, None], cut[None], off_t)

    # --- defence: man-to-man, help on a drive
    man = pos[opp]
    to_b = basket - man
    d_man = jnp.linalg.norm(to_b, axis=1)
    on_ball = opp == h
    gm = S("def_pressure", 1.5, 1.0, 0.5)
    gap_d = jnp.where(on_ball, jnp.where(d_man > 8.0, 1.6 * gm, 0.9 * gm), 0.0)
    def_t = jnp.where(on_ball[:, None], man + _unit(to_b) * gap_d[:, None],
                      man + S("def_pressure", 0.45, 0.3, 0.15) * to_b + 0.2 * (ref - man))
    guard_of_h = jnp.clip(hc - (1 - team) * N, 0, N - 1)
    beaten = they_hold & (d_rim < 3.5) & (jnp.linalg.norm(me_pos[guard_of_h] - basket) > d_rim + 0.3)
    helper_d = jnp.where(on_ball, 1e3, jnp.linalg.norm(me_pos - (me + basket) / 2, axis=1))
    helper = jnp.argmin(helper_d)
    def_t = jnp.where((beaten & (j == helper))[:, None], (basket + _unit(me - basket) * 1.0)[None], def_t)

    # --- rebounds: two crash, one stays back; defenders box out their man
    # the farthest stays back, unless he is clearly the tallest: then the next farthest
    d_bk = jnp.linalg.norm(me_pos - basket, axis=1)
    h_mine = st.body[mine, 0]
    tall = (j == jnp.argmax(h_mine)) & (h_mine.max() - h_mine.min() > 0.03)
    far_one = jnp.argmax(jnp.where(tall, -1.0, d_bk))
    crash = jnp.where((j == (far_one + 1) % N)[:, None], jnp.array([sp.basket_x - 1.0, 1.3])[None],
                      jnp.array([sp.basket_x - 1.0, -1.3])[None])
    crash = jnp.where((j == far_one)[:, None], jnp.array([-2.5, 0.0])[None], crash)
    if style is not None:
        # 0-3 crash (the nearest first, a clearly tallest player always), the rest get back
        n_crash = jnp.floor(style[STYLES["basketball"].index("crash_boards")] * 2.999 + 0.5)
        rank = jnp.argsort(jnp.argsort(jnp.where(tall, -1.0, d_bk)))
        c_spots = jnp.array([[sp.basket_x - 1.0, 1.3], [sp.basket_x - 1.0, -1.3], [sp.basket_x - 1.8, 0.0]])
        b_spots = jnp.array([[-2.5, 0.0], [-1.0, 4.5], [-1.0, -4.5]])
        crash = jnp.where((rank < n_crash)[:, None], c_spots[rank], b_spots[jnp.clip(rank - n_crash, 0).astype(int)])
    box = basket + _unit(man - basket) * jnp.minimum(d_man * 0.6, 1.8)[:, None]
    if style is not None:
        # all three of theirs on the glass, nobody back: our furthest man leaks out to the top for the outlet
        leak = (d_man < 3.5).all() & (j == jnp.argmax(d_bk))
        box = jnp.where(leak[:, None], jnp.array([-3.2, 0.0])[None], box)
    targets = jnp.where(attack, jnp.where(rebounding, crash, off_t), jnp.where(rebounding, box, def_t))
    targets = jnp.where((chase_on & (j == chaser))[:, None], p_int[mine][chaser][None], targets)
    lim = jnp.array([sp.half - sp.p_r, sp.hw - sp.p_r])
    targets = jnp.clip(targets, -lim, lim)
    near_ball = jnp.linalg.norm(ball[:2] - me_pos, axis=1)
    active = (chase_on & (j == chaser)) | rebounding | ~attack        # defenders keep with their man
    des = _steer(sp, targets, me_pos, style, active, near_ball)
    if style is not None:
        # a defender who just reached (steal or block) is off balance for the attempt's cool-down
        off_bal = ~attack & (st.p_recover[mine] > 0) & (pz[mine] <= 0.0)
        des = des * jnp.where(off_bal, jnp.minimum(1.0, OFF_BALANCE / (jnp.linalg.norm(des, axis=1) + 1e-9)), 1.0)[:, None]

    # defenders reach for the ball now and then, and jump at a shooter's jump
    steal = (they_hold & (near_ball < sp.steal_r * 0.9 + 0.9 * ar[mine])
             & jax.random.bernoulli(k_steal, S("def_pressure", 0.03, 0.15, 0.35), (N,)))
    shooter_up = they_hold & (pz[hc] > 0.05) & (jnp.linalg.norm(me_pos - me, axis=1) < 1.5)
    block = free & st.shot_live & ~attack & (near_ball < 1.5)
    acts = jnp.zeros((N, te.ACT_DIM)).at[:, 3].set(jnp.where(steal | block, 1.0, -1.0))
    acts = acts.at[:, 2].set(jnp.where(shooter_up & (pz[mine] <= 0.0), 1.0, -1.0))
    acts = acts.at[:, 0].set(des[:, 0]).at[:, 1].set(des[:, 1])
    hand_row = we_hold & (j == hc - team * N)
    acts = jnp.where(hand_row[:, None], a_hand[None], acts)
    return jnp.where(live, acts, idle_action(sp))
