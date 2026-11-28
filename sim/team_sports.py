"""Pitch, court, ball and player constants for the team sports (SI units, no wind).

Same world frame as sim/sports.py: x along the pitch/court (halfway line or net at x=0,
team 0 defends x<0 and attacks +x), y across, z up.
"""
from typing import NamedTuple


class TeamSport(NamedTuple):
    name: str
    kind: str                # "soccer" | "volleyball"
    n: int                   # players per side (static: array shapes depend on it)
    half: float              # halfway line (or net) to the end line / goal line
    hw: float                # half width
    # ball. drag_k, lift_k, e_floor, mu_floor, alpha and ball_r are the names sim/env.py's
    # ball_accel and floor_bounce read, so those helpers are shared unchanged.
    ball_r: float
    drag_k: float            # quadratic drag: a = -drag_k * |v| * v   [1/m]
    e_floor: float
    mu_floor: float
    alpha: float             # I / (m r^2)
    # players
    p_r: float               # body radius for player/player and ball/body contact
    p_vmax: float
    p_amax: float
    reach_r: float           # soccer: horizontal kick reach; volleyball: reach sphere radius
    reach_z: float           # soccer: highest contact (head); volleyball: reach sphere centre
    x_back: float            # room behind the end line (volleyball)
    y_side: float            # room beside the sideline (volleyball)
    # touches
    touch_vmin: float
    touch_vmax_low: float    # max launch speed for a contact at touch_low_z
    touch_vmax_high: float   # ... at touch_high_z (soccer: header; volleyball: jumping spike)
    touch_low_z: float
    touch_high_z: float
    elev_min: float          # degrees
    elev_max: float
    sigma0: float            # aim noise (degrees) for an easy touch
    sigma1: float            # extra aim noise at max difficulty
    touch_cool: float        # seconds before the same player can touch again
    point_time_max: float
    lift_k: float = 0.0      # no Magnus lift (the shared ball_accel skips it)
    roll_k: float = 0.0      # rolling resistance coefficient: a = roll_k * g while rolling
    # soccer
    e_wall: float = 0.0
    wall_t: float = 1.0      # tangential speed kept in a wall bounce
    goal_w: float = 0.0
    goal_h: float = 0.0
    goal_d: float = 0.0      # depth of the goal behind the line
    post_r: float = 0.0
    e_post: float = 0.0
    e_body: float = 0.0
    body_h: float = 0.0
    keeper: bool = False     # player 0 of each team is a goalkeeper
    box_x: float = 0.0       # keeper area: depth from the goal line, half width
    box_y: float = 0.0
    catch_r: float = 0.0
    throw_vmax: float = 0.0
    tackle_r: float = 0.0
    tackle_time: float = 0.0  # lunge + recovery; the lunge is the first TACKLE_LUNGE seconds
    tackle_speed: float = 0.0  # speed factor while recovering
    half_len: float = 0.0    # seconds of play per half (stopped clock)
    kick_form: tuple = ()    # kick-off formations in the team's own frame, player order
    def_form: tuple = ()
    # volleyball
    jump_v: float = 0.0
    net_h: float = 0.0
    p_x_min: float = 0.0     # feet stay at least this far from the net
    net_touch_x: float = 0.0  # an airborne player closer than this to the net touches it
    block_top: float = 0.0   # hands height above the feet with arms up (standing)
    standing_frac: float = 1.0  # share of the spike speed range reachable without jumping
    serve_vmin: float = 0.0
    serve_vmax: float = 0.0       # float serve
    serve_vmax_jump: float = 0.0
    serve_elev_min: float = 0.0
    serve_elev_max: float = 0.0
    serve_z: float = 0.0     # contact height of a standing serve
    serve_back: float = 0.0  # server's distance behind the end line


# Soccer, futsal-like, indoors with boards all round so the ball never leaves play.
# Size-5 ball: 0.43 kg, r = 0.11 m (IFAB Law 2). Drag C_D ~0.25 at kicking speeds
# (supercritical; Goff & Carre 2009, Am. J. Phys. 77, 1020): k = 0.5*rho*C_D*A/m.
# FIFA Quality rebound test (2 m drop onto steel -> 120-165 cm): COR ~0.8 on a hard floor.
# Rolling resistance 0.05: the FIFA ball-roll test (released from a 1 m, 45-degree ramp)
# gives 4-12 m on artificial turf, i.e. ~0.07-0.2; a hard indoor floor rolls further, and
# 0.05 puts that test at ~11 m. Boards: COR 0.6 (assumption, no data found).
# Pitch: futsal is 40 x 20 m for 5 a side (~80 m^2 per player). Scaled by player count:
# 3v3 on 28 x 16 m with futsal goals (3 x 2 m) and keepers; 2v2 on 20 x 12 m with small
# 2 x 1 m goals and no keepers, as in cage/street formats.
_SA = 3.14159265 * 0.11**2
_SOCCER = dict(
    kind="soccer", ball_r=0.11, drag_k=0.5 * 1.2 * 0.25 * _SA / 0.43,
    e_floor=0.8, mu_floor=0.5, alpha=2 / 3, roll_k=0.05,
    p_r=0.3, p_vmax=7.0, p_amax=6.0, reach_r=0.75, reach_z=2.0, x_back=0.0, y_side=0.0,
    # foot strikes up to ~28 m/s (hard shots), headers up to ~12 m/s
    touch_vmin=1.0, touch_vmax_low=28.0, touch_vmax_high=12.0, touch_low_z=0.5, touch_high_z=1.7,
    elev_min=0.0, elev_max=60.0, sigma0=2.0, sigma1=8.0, touch_cool=0.3, point_time_max=0.0,
    e_wall=0.6, wall_t=0.85, goal_d=1.0, post_r=0.04, e_post=0.7, e_body=0.3, body_h=1.8,
    catch_r=1.1, throw_vmax=20.0, tackle_r=1.3, tackle_time=0.8, tackle_speed=0.3,
    half_len=180.0,
)
SOCCER_2V2 = TeamSport(
    name="soccer_2v2", n=2, half=10.0, hw=6.0, goal_w=2.0, goal_h=1.0,
    kick_form=((-0.45, 0.0), (-4.0, -3.0)), def_form=((-3.5, 1.0), (-7.0, -1.5)),
    **_SOCCER,
)
SOCCER_3V3 = TeamSport(
    name="soccer_3v3", n=3, half=14.0, hw=8.0, goal_w=3.0, goal_h=2.0,
    keeper=True, box_x=4.0, box_y=4.0,
    kick_form=((-13.2, 0.0), (-0.45, 0.0), (-5.0, -4.0)),
    def_form=((-13.2, 0.0), (-3.5, 1.5), (-7.0, -2.5)),
    **_SOCCER,
)

# Beach volleyball 2v2, FIVB Official Beach Volleyball Rules 2025-2028: court 16 x 8 m,
# free zone >= 3 m, net 2.43 m (men; 2.24 m women), antennae at the sidelines; ball
# 66-68 cm round (r = 0.1066 m), 260-280 g. Drag C_D ~0.4 (assumption between the
# subcritical ~0.45 and post-crisis ~0.2 values for volleyballs): terminal velocity ~18 m/s.
# Sand: the first floor contact ends the rally, so the bounce barely matters.
# Players (~1.95 m men): sand slows them (5 m/s), jump ~0.6 m (3.45 m/s), standing reach
# 2.6 m, so spikes are met at ~3.2 m; block hands to ~2.5 m standing. Spikes reach
# ~25-28 m/s, sets and passes far less.
_VA = 3.14159265 * 0.1066**2
VOLLEYBALL = TeamSport(
    name="volleyball", kind="volleyball", n=2, half=8.0, hw=4.0,
    ball_r=0.1066, drag_k=0.5 * 1.2 * 0.4 * _VA / 0.27, e_floor=0.25, mu_floor=0.6, alpha=2 / 3,
    p_r=0.3, p_vmax=5.0, p_amax=8.0, reach_r=1.15, reach_z=1.45, x_back=4.0, y_side=3.0,
    touch_vmin=2.0, touch_vmax_low=16.0, touch_vmax_high=27.0, touch_low_z=1.2, touch_high_z=3.2,
    elev_min=-60.0, elev_max=85.0, sigma0=1.0, sigma1=4.0, touch_cool=0.3, point_time_max=30.0,
    jump_v=3.45, net_h=2.43, p_x_min=0.15, net_touch_x=0.25, block_top=2.5, standing_frac=0.35,
    serve_vmin=8.0, serve_vmax=19.0, serve_vmax_jump=25.0, serve_elev_min=-15.0, serve_elev_max=40.0,
    serve_z=2.55, serve_back=1.0,
)

TEAM_SPORTS = {"soccer_2v2": SOCCER_2V2, "soccer_3v3": SOCCER_3V3, "volleyball": VOLLEYBALL}
