"""RL tactics players: a policy network plans, the hand-written body plays.

A tactics player decides once per shot it faces, as soon as it has read the opponent's
stroke (its reaction time after it), and once when a point is set up: where its next shot
goes, how hard and how high, and where it waits (scripted.TACTIC). The plan is held in the
state until the next decision, and the scripted player moves and swings to carry it out, so
the play looks as human as the bot's whatever the network learns.
"""
import jax
import jax.numpy as jnp

from sim import env, scripted

OBS_DIM = env.OBS_DIM_TRAITS + env.TACTIC_DIM + 1      # + its own held plan and "deciding now"


def deciding(st: env.State):
    """(2,) whether each player makes a new plan this step."""
    new_point = (st.phase == env.SERVE) & (st.phase_t == 0.0)
    out = []
    for i in (0, 1):
        since = st.p_swing[1 - i]
        read = (st.last_hitter == 1 - i) & (since >= st.body[i, 3]) & (since < st.body[i, 3] + env.DECISION_DT)
        out.append(new_point | read)
    return jnp.stack(out)


def observe(sp, st: env.State):
    """(2, OBS_DIM): the env's human observation plus each player's held plan and decision flag."""
    obs = env.observe(sp, st, traits=True)
    return jnp.concatenate([obs, jnp.clip(st.tactic, -1.0, 1.0), deciding(st)[:, None].astype(jnp.float32)], -1)


def hold(st: env.State, plans, decide):
    """Keep each player's plan unless it is deciding now."""
    return st._replace(tactic=jnp.where(decide[:, None], plans, st.tactic))


def play(sp, st: env.State, key, bot=(False, False)):
    """Env actions for both players from their held plans (bot[i]: player i is the baseline bot)."""
    k0, k1 = jax.random.split(key)
    return jnp.stack([scripted.action(sp, st, i, k, tactic=None if b else st.tactic[i]) for i, k, b in zip((0, 1), (k0, k1), bot)])
