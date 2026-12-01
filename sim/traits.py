"""Human body traits: height, arm span and handedness, drawn from real adult distributions.

A body is (height m, arm span m, hand, reaction s, misread, fatigue, agility) with hand +1 for
right-handed and -1 for left. Reaction is how late the player sees the world; misread is how far off its
read of where the ball will land is, in metres per second of flight still to go (so the read
sharpens as the ball comes in). Fatigue is fitness: the share of top speed a player loses
over a long rally or spell of running (0 never tires). Agility scales top speed and acceleration
(1 is the sport's usual player). Reaction, misread, fatigue and agility are model choices: simple
visual reaction times in young adults are ~0.2-0.25 s, quicker in athletes.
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
DIM = 7
DEFAULT = np.array([H_REF, H_REF, 0.0, 0.0, 0.0, 0.0, 1.0], np.float32)   # no hand side, perfect perception, tireless
REACTION = (0.20, 0.025, 0.13, 0.30)     # mean, sd, min, max (s)
MISREAD = (0.5, 0.08, 0.25, 0.8)         # mean, sd, min, max (m per s of flight left)
FATIGUE = (0.25, 0.08, 0.05, 0.5)        # mean, sd, min, max (share of top speed lost when tired)
AGILITY = (1.0, 0.06, 0.8, 1.2)          # mean, sd, min, max (times the sport's top speed and acceleration)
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
    agility = np.clip(rng.normal(*AGILITY[:2], n), *AGILITY[2:])
    return np.stack([h, span, hand, react, misread, fatigue, agility], 1).astype(np.float32)


def pad(bodies) -> np.ndarray:
    """Short bodies (height, span, hand, ...) completed with the default body's later traits."""
    b = np.asarray(bodies, np.float32)
    return np.concatenate([b, np.broadcast_to(DEFAULT[b.shape[-1]:], b.shape[:-1] + (DIM - b.shape[-1],))], -1)


def describe(body) -> str:
    h, _, hand, react, _, fatigue, agility = pad(body)
    return (f"{h * 100:.0f} cm, {'left' if hand < 0 else 'right'}-handed, reacts in {react * 1000:.0f} ms, "
            f"tires {fatigue * 100:.0f}%, agility {agility:.2f}")
