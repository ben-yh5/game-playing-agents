"""Hand-written baseline player: chase the predicted landing spot, aim with a solver.

Used to see the sim before any training, and as a fixed yardstick during training."""
import jax
import jax.numpy as jnp

from . import env
from .sports import Sport

N_ELEV = 25
_GRID = jnp.linspace(-1.0, 1.0, N_ELEV)


def _solve_elevation(sp: Sport, contact, a, m, target_dist, serve, clearance, down=False):
    """Pick the elevation action that lands closest to target_dist past the net."""
    def land(e):
        aa = a.at[5].set(e)
        vel, w, _ = env.shot(sp, aa, m, contact[2], 0.0, 0.0, None, serve, noise=False)
        x, _, _, zm = env.predict_landing(sp, contact, vel, w)
        return x * m, zm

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
    return best(jnp.clip(coarse + _GRID * step, -1.0, 1.0))   # refine around the coarse pick


def action(sp: Sport, st: env.State, i: int, key):
    m = env.M[i]
    me = st.p_pos[i] * m
    ball = st.ball_pos * jnp.array([m, m, 1.0])
    bvel = st.ball_vel * jnp.array([m, m, 1.0])
    pred = st.pred[:2] * m
    serving = (st.phase == env.SERVE) & (st.server == i)
    incoming = (st.phase == env.RALLY) & (st.last_hitter != i) & ~st.grounded

    # --- movement target
    home = jnp.array([-3.3, 0.0]) if sp.floor_stops else jnp.array([-sp.half - 0.5, 0.0])
    if sp.floor_stops:
        target = pred + jnp.array([-0.3, 0.0])
    else:
        dir_h = bvel[:2] / (jnp.linalg.norm(bvel[:2]) + 1e-6)
        # before the bounce run to where it will be ~2.5 m after bouncing; after it, meet it early
        target = jnp.where(st.bounces == 0, pred + dir_h * 2.5, pred - dir_h * 1.5)
        # volley when the ball is about to pass at a comfortable height
        target = jnp.where((ball[0] < 0) & (ball[2] > 0.6) & (ball[2] < 2.0) & (st.bounces == 0)
                           & ~st.is_serve, ball[:2] + jnp.array([-0.6, 0.0]), target)
    target = jnp.where(incoming & (pred[0] < 0.5), target, home)
    des = (target - me) * 3.0 / sp.p_vmax

    # --- shot choice
    k1, k2 = jax.random.split(jax.random.fold_in(key, i))
    if sp.floor_stops:
        deep = jax.random.bernoulli(k1, 0.6)
        smash = (ball[2] > 2.1) & (me[0] > -4.5) & jax.random.bernoulli(jax.random.fold_in(k1, 7), 0.8)
        tx = jnp.where(smash, 3.5, jnp.where(deep, 5.8, 2.7))
        ty = jax.random.uniform(k2, (), minval=-1.8, maxval=1.8)
        speed = jnp.where(smash, 0.7, jnp.where(deep, 0.45, 0.05))
    else:
        tx = jax.random.uniform(k1, (), minval=7.5, maxval=10.5)
        ty = jax.random.uniform(k2, (), minval=-2.8, maxval=2.8)
        speed = jnp.array(0.15)
        smash = jnp.array(False)
    srv_ty = st.side * (1.2 if sp.floor_stops else 2.0)
    srv_tx = 2.6 if sp.floor_stops else 5.4
    tx = jnp.where(serving, srv_tx, tx)
    ty = jnp.where(serving, srv_ty, ty)
    speed = jnp.where(serving, -0.5 if sp.floor_stops else -0.3, speed)

    # swing only once the ball is already in reach, so the aim uses the true contact point
    centre = jnp.array([me[0], me[1], sp.reach_z + st.p_z[i]])
    to_ball = ball - centre
    dist = jnp.linalg.norm(to_ball)
    entry = centre + to_ball / (dist + 1e-6) * jnp.minimum(dist, 0.9 * sp.reach_r)
    leaving = jnp.dot(to_ball, bvel) > 0
    in_reach = (dist < 0.75 * sp.reach_r) | ((dist < sp.reach_r) & leaving)
    contact = jnp.where(serving | in_reach, ball, entry)
    az = jnp.arctan2(ty - contact[1], tx - contact[0])
    a6 = jnp.clip(az / jnp.deg2rad(sp.az_max), -1.0, 1.0)
    a = jnp.zeros(env.ACT_DIM).at[4].set(speed).at[6].set(a6).at[7].set(0.3)
    clearance = jnp.where(serving, 0.15, 0.3 if sp.floor_stops else 0.5)
    a5 = _solve_elevation(sp, contact * jnp.array([m, m, 1.0]), a, m, tx, serving, clearance,
                          smash & ~serving)

    jump = (ball[2] > sp.reach_z + sp.reach_r - 0.3) & incoming & (jnp.abs(ball[0] - me[0]) < 1.5)
    return a.at[0].set(des[0]).at[1].set(des[1]).at[2].set(jnp.where(jump, 1.0, -1.0)) \
            .at[3].set(jnp.where(in_reach, 1.0, -1.0)).at[5].set(a5)


def random_action(key):
    return jax.random.uniform(key, (env.ACT_DIM,), minval=-1.0, maxval=1.0)
