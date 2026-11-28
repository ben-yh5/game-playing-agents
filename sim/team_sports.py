"""Pitch, court, ball and player constants for the team sports (SI units, no wind).

Same world frame as sim/sports.py: x along the pitch/court (halfway line or net at x=0,
team 0 defends x<0 and attacks +x), y across, z up.
"""
from typing import NamedTuple


class TeamSport(NamedTuple):
    name: str
    kind: str                # "soccer" | "volleyball" | "basketball"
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
    reach_r: float           # soccer: horizontal kick reach; volleyball, basketball (block): reach sphere radius
    reach_z: float           # soccer: highest contact (head); volleyball, basketball: reach sphere centre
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
    catch_r: float = 0.0     # soccer keeper; basketball: horizontal hands reach for a free ball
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
    # basketball (one basket at +x; x from the court centre)
    basket_x: float = 0.0    # rim centre
    rim_z: float = 0.0
    rim_r: float = 0.0       # inner radius
    rim_t: float = 0.0       # tube radius of the ring
    e_rim: float = 0.0
    board_x: float = 0.0     # backboard face
    board_w: float = 0.0
    board_z: float = 0.0     # bottom edge
    board_h: float = 0.0
    e_board: float = 0.0
    arc_r: float = 0.0       # 2-point arc radius from the rim centre ...
    arc_y: float = 0.0       # ... and the straight parts' distance from the centre line
    key_w: float = 0.0       # restricted area (key) width, free-throw line distance from the end line
    ft_x: float = 0.0
    nocharge_r: float = 0.0
    shot_vmin: float = 0.0
    shot_vmax: float = 0.0
    shot_elev_min: float = 0.0
    shot_elev_max: float = 0.0
    shot_z: float = 0.0      # release height of a standing shot (+ jump height)
    shot_sig0: float = 0.0   # execution noise as a miss at the rim (m, std): base + per metre
    shot_sig1: float = 0.0
    shot_def: float = 0.0    # noise multiplier per unit of defender pressure ...
    shot_move: float = 0.0   # ... per m/s of the shooter's run (beyond layup pace)
    hold_vmax: float = 0.0   # walking pace while holding the ball (no travelling rule instead)
    dribble_vmax: float = 0.0
    hand_z: float = 0.0      # dribble hand height
    push_v: float = 0.0      # dribble push speed
    catch_top: float = 0.0   # highest catch above the feet
    steal_r: float = 0.0
    steal_dribble: float = 0.0  # success chance of a steal attempt on a dribble / a held ball
    steal_hold: float = 0.0
    attempt_cool: float = 0.0   # after a failed steal or a block attempt
    shot_clock: float = 0.0
    game_len: float = 0.0
    game_to: int = 0


# Soccer, futsal-like, indoors with boards all round so the ball never leaves play.
# Size-5 ball: 0.43 kg, r = 0.11 m (IFAB Law 2). Drag C_D ~0.25 at kicking speeds
# (supercritical; Goff & Carre 2009, Am. J. Phys. 77, 1020): k = 0.5*rho*C_D*A/m.
# FIFA Quality rebound test (2 m drop onto steel -> 120-165 cm): COR ~0.8 on a hard floor.
# Rolling resistance 0.05: the FIFA ball-roll test (released from a 1 m, 45-degree ramp)
# gives 4-12 m on artificial turf, i.e. ~0.07-0.2; a hard indoor floor rolls further, and
# 0.05 puts that test at ~11 m. Boards: COR 0.6 (assumption, no data found).
# Pitch: futsal is 40 x 20 m for 5 a side (~80 m^2 per player). Scaled by player count:
# 3v3 on 28 x 16 m with futsal goals (3 x 2 m) and keepers.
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

# Basketball 3x3, FIBA 3x3 Basketball Rules of the Game (2022, art. 1-11) and FIBA Official
# Basketball Rules / Basketball Equipment (2024) for the basket. (Values from those documents;
# the online copies could not be fetched here to re-check them.)
# Half court 15 m wide x 11 m from the end line (3x3 art. 1), 2-point arc 6.75 m from the
# rim centre with straight parts 0.90 m inside the sidelines; rim 3.05 m high, inner diameter
# 0.45 m (0.459 max), steel ring 16-20 mm thick, inner edge 0.15 m from the backboard face;
# backboard 1.80 x 1.05 m with its lower edge 2.90 m up and its face 1.20 m inside the end
# line, so the rim centre is 1.20 + 0.15 + 0.225 = 1.575 m from the end line. Key 4.90 m wide,
# free-throw line 5.80 m from the end line, no-charge semicircle 1.25 m.
# Ball: size 7 as asked (FIBA size 7: 0.749-0.780 m round, 567-650 g; the 3x3 ball is size 6
# with size-7 weight), r = 0.12 m, 0.62 kg. Drag C_D 0.54 (Okubo & Hubbard 2006, Sports
# Engineering 9: 1-13): terminal velocity ~20 m/s. Bounce: dropped from 1.80 m (bottom of the
# ball) it must rebound to 1.20-1.40 m (FIBA Equipment): COR 0.88, which with the drag on the
# way down and up rebounds ~1.28 m (sqrt(1.30 / 1.80) = 0.85 without drag only reaches ~1.20 m).
# Ball/rim and ball/backboard COR 0.6 (assumptions: a flexible steel ring and a glass board
# both give a ball noticeably less bounce than the floor; no reference measurement found).
# Shot clock 12 s, 10 minutes playing time, first to 21 wins; 1 point inside the arc, 2 behind.
# Players (~1.95 m): sprint 7 m/s, standing reach ~2.5 m, jump ~0.5 m (3.1 m/s take-off), a
# shot released ~2.25 m up standing (+ the jump height).
_BA = 3.14159265 * 0.12**2
BASKETBALL = TeamSport(
    name="basketball", kind="basketball", n=3, half=5.5, hw=7.5,
    ball_r=0.12, drag_k=0.5 * 1.2 * 0.54 * _BA / 0.62, e_floor=0.88, mu_floor=0.6, alpha=2 / 3, roll_k=0.03,
    p_r=0.3, p_vmax=7.0, p_amax=7.0, reach_r=0.5, reach_z=2.45, x_back=2.0, y_side=2.0,
    # passes: 2-14 m/s, -30 (bounce pass) to 60 degrees (lob)
    touch_vmin=2.0, touch_vmax_low=14.0, touch_vmax_high=14.0, touch_low_z=0.0, touch_high_z=3.0,
    elev_min=-30.0, elev_max=60.0, sigma0=1.0, sigma1=4.0, touch_cool=0.3, point_time_max=0.0,
    e_body=0.3, body_h=2.0, catch_r=0.6, jump_v=3.1,
    basket_x=5.5 - 1.575, rim_z=3.05, rim_r=0.225, rim_t=0.009, e_rim=0.6,
    board_x=5.5 - 1.2, board_w=1.8, board_z=2.9, board_h=1.05, e_board=0.6,
    arc_r=6.75, arc_y=7.5 - 0.9, key_w=4.9, ft_x=5.5 - 5.8, nocharge_r=1.25,
    shot_vmin=4.0, shot_vmax=12.0, shot_elev_min=20.0, shot_elev_max=75.0, shot_z=2.25,
    shot_sig0=0.06, shot_sig1=0.014, shot_def=1.2, shot_move=0.25,
    hold_vmax=1.0, dribble_vmax=6.0, hand_z=0.85, push_v=3.0, catch_top=2.5,
    steal_r=0.8, steal_dribble=0.06, steal_hold=0.02, attempt_cool=0.6,
    shot_clock=12.0, game_len=600.0, game_to=21,
)

TEAM_SPORTS = {"soccer_3v3": SOCCER_3V3, "volleyball": VOLLEYBALL, "basketball": BASKETBALL}
