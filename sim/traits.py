"""Human body traits: height, arm span and handedness, drawn from real adult distributions.

A body is (height m, arm span m, hand, reaction s, misread, fatigue) with hand +1 for
right-handed and -1 for left. Reaction is how late the player sees the world; misread is how far off its
read of where the ball will land is, in metres per second of flight still to go (so the read
sharpens as the ball comes in). Fatigue is fitness: the share of top speed a player loses
over a long rally or spell of running (0 never tires). Reaction, misread and fatigue are model choices: simple visual
reaction times in young adults are ~0.2-0.25 s, quicker in athletes.
The sports' reach constants were set for a 1.75 m player; the default body (hand 0) has no
forehand side at all, so players without a body play exactly as before.

Sources:
- height: CDC/NCHS NHANES 2015-2018 adults (Fryar et al. 2021): men mean 175.3 cm,
  women 161.8 cm; standard deviations about 7.5 and 7.1 cm.
- arm span: about equal to height ("ape index" ~1.00, sd ~0.025 in adults).
- left-handedness: about 10.6% (Papadatou-Pastou et al. 2020 meta-analysis).
"""
import numpy as np

H_REF = 1.75
DIM = 6
DEFAULT = np.array([H_REF, H_REF, 0.0, 0.0, 0.0, 0.0], np.float32)   # no hand side, perfect perception, tireless
REACTION = (0.20, 0.025, 0.13, 0.30)     # mean, sd, min, max (s)
MISREAD = (0.5, 0.08, 0.25, 0.8)         # mean, sd, min, max (m per s of flight left)
FATIGUE = (0.25, 0.08, 0.05, 0.5)        # mean, sd, min, max (share of top speed lost when tired)
MEN = (1.753, 0.075)
WOMEN = (1.618, 0.071)
APE = (1.00, 0.025)
LEFT_SHARE = 0.106
ARM_FRAC = 0.39          # shoulder-to-fingertip ~ (span - shoulder width) / 2 ~ 0.39 x span


def sample(rng: np.random.Generator, n: int) -> np.ndarray:
    """(n, DIM) bodies from the adult population (half men, half women)."""
    men = rng.random(n) < 0.5
    h = np.where(men, rng.normal(*MEN, n), rng.normal(*WOMEN, n))
    span = h * rng.normal(*APE, n)
    hand = np.where(rng.random(n) < LEFT_SHARE, -1.0, 1.0)
    react = np.clip(rng.normal(*REACTION[:2], n), *REACTION[2:])
    misread = np.clip(rng.normal(*MISREAD[:2], n), *MISREAD[2:])
    fatigue = np.clip(rng.normal(*FATIGUE[:2], n), *FATIGUE[2:])
    return np.stack([h, span, hand, react, misread, fatigue], 1).astype(np.float32)


def pad(bodies) -> np.ndarray:
    """Bodies saved before reaction/misread/fatigue existed get perfect perception and never tire (as they played)."""
    b = np.asarray(bodies, np.float32)
    if b.shape[-1] == DIM:
        return b
    return np.concatenate([b, np.zeros(b.shape[:-1] + (DIM - b.shape[-1],), np.float32)], -1)


def inherit(rng: np.random.Generator, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Children's bodies: a parent's (or the two parents' average) plus a little variation."""
    a = np.atleast_2d(a)
    base = a if b is None else np.where(np.atleast_2d(b)[:, :1] > 0, (a + np.atleast_2d(b)) / 2, a)
    n = len(base)
    h = base[:, 0] + rng.normal(0, 0.02, n)
    span = h * (base[:, 1] / base[:, 0] + rng.normal(0, 0.005, n))
    flip = rng.random(n) < 0.05
    hand = np.where(flip, -a[:, 2], a[:, 2])
    react = np.clip(base[:, 3] + rng.normal(0, 0.01, n), *REACTION[2:])
    misread = np.clip(base[:, 4] + rng.normal(0, 0.03, n), *MISREAD[2:])
    fatigue = np.clip(base[:, 5] + rng.normal(0, 0.02, n), *FATIGUE[2:])
    return np.stack([h, span, hand, react, misread, fatigue], 1).astype(np.float32)


def describe(body) -> str:
    h, _, hand, react, _, fatigue = pad(body)
    return (f"{h * 100:.0f} cm, {'left' if hand < 0 else 'right'}-handed, reacts in {react * 1000:.0f} ms, "
            f"tires {fatigue * 100:.0f}%")
