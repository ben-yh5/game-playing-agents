"""RL tactics players: a policy network plans, the hand-written body plays.

A tactics player decides once per shot it faces, as soon as it has read the opponent's
stroke (its reaction time after it), and once when a point is set up: where its next shot
goes, how hard, how high or with what spin, and where it waits (scripted.TACTICS). The plan is held in the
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


# share of the training noise in tournament and site plans: always taking the average plan, table
# tennis players never missed (89% of top-4 rallies timed out), with all of it they mostly miss
# (37% of points vs the bot, 83% without); tennis rallies end either way
NOISE = {"tennis": 0.25, "table_tennis": 0.75}


def choose(params, obs, key, noise):
    """A tactics player's plan in tournaments and on the site: its average plan plus some noise."""
    from train import networks as nets
    m = nets.policy_mean(params, obs)
    return jnp.clip(m + noise * jnp.exp(nets.log_std(params)) * jax.random.normal(key, m.shape), -1.0, 1.0)


def play(sp, st: env.State, key, bot=(False, False)):
    """Env actions for both players from their held plans (bot[i]: player i is the baseline bot)."""
    k0, k1 = jax.random.split(key)
    return jnp.stack([scripted.action(sp, st, i, k, tactic=None if b else st.tactic[i]) for i, k, b in zip((0, 1), (k0, k1), bot)])


def make_rollout(sp, cfg):
    """Like ppo.make_rollout, for tactics players: the learner is player 0 and its decisions are
    marked in traj["mask"] (only they move the policy; the value is fitted at every step)."""
    from train import networks as nets
    from train.ppo import env_step

    G, N, T = cfg.groups, cfg.num_envs, cfg.rollout_len
    step_v = jax.vmap(lambda st, a: env_step(sp, st, a))
    obs_v = jax.vmap(lambda st: observe(sp, st))
    dec_v = jax.vmap(deciding)
    hold_v = jax.vmap(hold)
    play_v = jax.vmap(lambda st, k: play(sp, st, k))
    opp_act = jax.vmap(nets.sample_action)          # over groups

    def rollout(learner, opps, st, key, shaping):
        def body(c, _):
            st, key = c
            key, k0, k1, k2 = jax.random.split(key, 4)
            obs, dec = obs_v(st), dec_v(st)
            o0 = obs[:, 0]
            p0 = nets.sample_action(learner, o0, k0)
            p1 = opp_act(opps, obs[:, 1].reshape(G, N // G, -1), jax.random.split(k1, G)).reshape(N, -1)
            st = hold_v(st, jnp.stack([p0, p1], 1), dec)
            st2, r, info = step_v(st, play_v(st, jax.random.split(k2, N)))
            tr = {
                "obs": o0, "act": p0, "logp": nets.log_prob(learner, o0, p0), "val": nets.value(learner, o0),
                "mask": dec[:, 0].astype(jnp.float32),
                "rew": r + shaping * info["clean"] - cfg.timeout_penalty * info["reason"][:, env.R_TIMEOUT],
                "done": info["point_end"].astype(jnp.float32), "info": info,
            }
            return (st2, key), tr

        (st, key), traj = jax.lax.scan(body, (st, key), None, length=T)
        return st, traj, nets.value(learner, obs_v(st)[:, 0])

    return rollout
