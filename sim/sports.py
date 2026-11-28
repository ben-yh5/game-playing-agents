"""Court, ball and player constants for each sport (SI units, indoor, no wind).

World frame: x runs along the court (net at x=0, player 0 on x<0, player 1 on x>0),
y across the court, z up.
"""
from typing import NamedTuple


class Sport(NamedTuple):
    name: str
    # court
    half: float          # net to baseline
    hw: float            # singles half width
    net_center: float    # net height at the centre
    net_post: float      # net height at the posts
    post_y: float        # |y| of the posts
    serve_near: float    # service box |x| range
    serve_far: float
    # ball / shuttle
    ball_r: float
    drag_k: float        # quadratic drag: a = -drag_k * |v| * v   [1/m]
    lift_k: float        # 0.5 * rho * A / m, for Magnus lift (0 = no spin physics)
    e_floor: float       # vertical coefficient of restitution
    mu_floor: float      # sliding friction ball/court
    alpha: float         # moment of inertia I / (m r^2)
    floor_stops: bool    # shuttle: first floor contact ends its flight
    # players
    p_vmax: float
    p_amax: float
    jump_v: float        # 0 = no jumping
    reach_z: float       # centre of the reachable sphere above the feet
    reach_r: float
    x_back: float        # room behind the baseline
    y_side: float        # room beside the sideline
    # rally shots
    hit_vmin: float
    hit_vmax_low: float  # max launch speed for low contacts
    hit_vmax_high: float # max launch speed for high (overhead) contacts
    hit_low_z: float
    hit_high_z: float
    elev_min: float      # degrees
    elev_max: float
    az_max: float
    spin_min: float      # rad/s, + = topspin
    spin_max: float
    sigma0: float        # aim noise (degrees) for an easy shot
    sigma1: float        # extra aim noise at max difficulty
    # serve
    serve_vmin: float
    serve_vmax: float
    serve_elev_min: float
    serve_elev_max: float
    serve_spin_min: float
    serve_spin_max: float
    serve_pos_x: float   # server position in its own (mirrored) frame; y is +-, by side
    serve_pos_y: float
    serve_contact_dx: float
    serve_contact_z: float
    recv_pos_x: float
    recv_pos_y: float
    max_serves: int
    point_time_max: float
    # pickleball rules (defaults leave the other sports unchanged)
    kitchen: float = 0.0       # non-volley zone depth from the net (0 = none)
    two_bounce: bool = False   # the return of serve must also bounce before it is hit
    serve_lets: bool = True    # a serve that clips the net and lands in is replayed
    # raised playing surface (table tennis): the ball bounces only on the table, half x hw at
    # this height, and touching the floor ends the rally. 0 = the floor is the court.
    table_z: float = 0.0
    p_x_min: float = 0.15      # the players' feet stay at least this far from the net
    # serve toss, relative to the contact height: where the ball leaves the hand and how high
    # it goes (0 = just dropped); an overhead serve's contact height scales with the server
    toss_release: float = 0.0
    toss_apex: float = 0.0
    serve_overhead: bool = False


# Shuttle drag from terminal velocity ~6.7 m/s (Cohen et al. 2015, "The aerodynamic wall"):
# k = g / v_t^2.
BADMINTON = Sport(
    name="badminton",
    half=6.70, hw=2.59, net_center=1.524, net_post=1.55, post_y=3.05,
    serve_near=1.98, serve_far=6.70,
    ball_r=0.03, drag_k=9.81 / 6.7**2, lift_k=0.0,
    e_floor=0.0, mu_floor=0.0, alpha=0.0, floor_stops=True,
    p_vmax=5.0, p_amax=14.0, jump_v=3.0, reach_z=1.35, reach_r=1.25,
    x_back=2.0, y_side=1.5,
    hit_vmin=4.0, hit_vmax_low=45.0, hit_vmax_high=85.0, hit_low_z=0.8, hit_high_z=2.4,
    elev_min=-50.0, elev_max=80.0, az_max=35.0, spin_min=0.0, spin_max=0.0,
    sigma0=0.6, sigma1=3.5,
    serve_vmin=4.0, serve_vmax=30.0, serve_elev_min=-10.0, serve_elev_max=60.0,
    serve_spin_min=0.0, serve_spin_max=0.0,
    serve_pos_x=-2.6, serve_pos_y=0.5, serve_contact_dx=0.35, serve_contact_z=1.0,
    toss_release=0.25,
    recv_pos_x=-3.0, recv_pos_y=0.6,
    max_serves=1, point_time_max=30.0,
)

# Tennis ball: m=57.7 g, r=3.35 cm, Cd~0.55, rho=1.2 -> k = 0.5*rho*Cd*A/m.
# Vertical COR 0.78 is calibrated so the ITF drop test (254 cm -> 135..147 cm
# rebound) passes with air drag included.
_A = 3.14159265 * 0.0335**2
TENNIS = Sport(
    name="tennis",
    half=11.885, hw=4.115, net_center=0.914, net_post=1.07, post_y=5.029,
    serve_near=0.0, serve_far=6.40,
    ball_r=0.0335, drag_k=0.5 * 1.2 * 0.55 * _A / 0.0577, lift_k=0.5 * 1.2 * _A / 0.0577,
    e_floor=0.78, mu_floor=0.5, alpha=0.55, floor_stops=False,
    p_vmax=6.5, p_amax=9.0, jump_v=0.0, reach_z=1.0, reach_r=1.45,
    x_back=6.4, y_side=3.66,
    hit_vmin=5.0, hit_vmax_low=30.0, hit_vmax_high=50.0, hit_low_z=0.5, hit_high_z=2.2,
    elev_min=-20.0, elev_max=50.0, az_max=35.0, spin_min=-150.0, spin_max=350.0,
    sigma0=0.6, sigma1=3.5,
    serve_vmin=20.0, serve_vmax=62.0, serve_elev_min=-12.0, serve_elev_max=12.0,
    serve_spin_min=-50.0, serve_spin_max=400.0,
    serve_pos_x=-12.185, serve_pos_y=0.8, serve_contact_dx=0.3, serve_contact_z=2.75,
    toss_release=-0.85, toss_apex=0.5, serve_overhead=True,
    recv_pos_x=-12.6, recv_pos_y=2.6,
    max_serves=2, point_time_max=40.0,
)

# Pickleball, from the USA Pickleball Official Rulebook (rule 2) and Equipment
# Standards Manual (2021, 2.D): court 20 x 44 ft, non-volley zone 7 ft, net 36 in at
# the sidelines / 34 in at the centre, posts 22 ft apart; ball 72.9-75.4 mm, 22.1-26.5 g.
# Outdoor 40-hole ball (74 mm, 26 g), Cd ~0.33 from free-flight fits at 5-13 m/s
# (J. Lindsey, Tennis Warehouse University, "Pickleball aerodynamics"; Steyn et al. 2025
# get 0.30): k = 0.033 /m, terminal velocity ~17 m/s (tennis ~22 m/s).
# Lift is weak: C_L ~ 0.195 * r w / v (Steyn et al. 2025), so lift_k is scaled by 0.195
# against the Cross & Lindsey C_L ~ r w / v used for tennis at low spin.
# COR 0.645 is calibrated so the drop test (78 in -> 30..34 in to the top of the ball,
# Equipment Standards 2.D.5) passes with air drag included.
# Hollow thin shell: alpha = 2/3. Ball/court friction 0.4 is an assumption (no data found).
_FT = 0.3048
_PA = 3.14159265 * 0.037**2
PICKLEBALL = Sport(
    name="pickleball",
    half=22 * _FT, hw=10 * _FT, net_center=34 * 0.0254,
    # posts at 11 ft; the parabolic net is 36 in at the 10 ft sideline
    net_post=34 * 0.0254 + 2 * 0.0254 / (10 / 11) ** 2, post_y=11 * _FT,
    serve_near=7 * _FT, serve_far=22 * _FT,
    ball_r=0.037, drag_k=0.5 * 1.2 * 0.33 * _PA / 0.026, lift_k=0.195 * 0.5 * 1.2 * _PA / 0.026,
    e_floor=0.645, mu_floor=0.4, alpha=2 / 3, floor_stops=False,
    # recommended playing area 30 x 60 ft: 8 ft behind the baselines, 5 ft beside the sidelines
    p_vmax=5.5, p_amax=9.0, jump_v=0.0, reach_z=0.95, reach_r=1.2,
    x_back=8 * _FT, y_side=5 * _FT,
    # solid paddle: pro drives ~25-27 m/s, overheads a little faster
    hit_vmin=2.0, hit_vmax_low=26.0, hit_vmax_high=30.0, hit_low_z=0.4, hit_high_z=2.0,
    elev_min=-25.0, elev_max=60.0, az_max=35.0, spin_min=-80.0, spin_max=150.0,
    sigma0=0.6, sigma1=3.5,
    # underhand serve, contact below the waist (rule 4.A), so it can only go upward
    serve_vmin=8.0, serve_vmax=20.0, serve_elev_min=0.0, serve_elev_max=35.0,
    serve_spin_min=-30.0, serve_spin_max=100.0,
    serve_pos_x=-(22 * _FT + 0.3), serve_pos_y=1.0, serve_contact_dx=0.3, serve_contact_z=0.7,
    toss_release=0.35,
    recv_pos_x=-(22 * _FT + 0.4), recv_pos_y=1.5,
    max_serves=1, point_time_max=40.0,
    # no service lets since 2021: a serve that clips the net and lands in is in play
    kitchen=7 * _FT, two_bounce=True, serve_lets=False,
)

# Table tennis, from the ITTF Statutes 2025 (Laws 2.1-2.3): table 2.74 x 1.525 m, top 76 cm
# above the floor; net 15.25 cm above the playing surface, posts 15.25 cm outside the
# sidelines; ball 40 mm, 2.7 g. Net heights here are measured from the floor.
# Drag: C_D ~0.47-0.55 over 2.5-17.5 m/s (Conti et al. 2026, "Physics models for sim-to-real
# transfer in professional-level robot table tennis", arXiv:2606.28805, Table I; ~0.55 at low
# speed as in Nakashima et al. 2010) -> C_D = 0.5, terminal velocity ~8.4 m/s.
# Lift uses the tennis C_L = r w / (2 r w + v), unscaled: within ~15% of the Conti et al.
# Magnus fits (Tables II-III) at 10 m/s for 200-600 rad/s, ~1.5x stronger at 17 m/s and
# 800 rad/s. Professional spin reaches ~1000 rad/s (same paper).
# Table contact: Coulomb friction mu = 0.25 and a thin shell (I = 2/3 m r^2), as in the
# Nakashima et al. contact model used there. COR 0.915 is calibrated so the Law 2.1.3 drop
# test (30 cm -> "about 23 cm") passes with air drag included.
_TA = 3.14159265 * 0.02**2
_TZ = 0.76
TABLE_TENNIS = Sport(
    name="table_tennis",
    half=1.37, hw=0.7625, net_center=_TZ + 0.1525, net_post=_TZ + 0.1525, post_y=0.7625 + 0.1525,
    serve_near=0.0, serve_far=1.37,
    ball_r=0.02, drag_k=0.5 * 1.2 * 0.5 * _TA / 0.0027, lift_k=0.5 * 1.2 * _TA / 0.0027,
    e_floor=0.915, mu_floor=0.25, alpha=2 / 3, floor_stops=False,
    # room behind and beside the table: the usual 14 x 7 m playing space
    p_vmax=3.5, p_amax=10.0, jump_v=0.0, reach_z=1.0, reach_r=1.05,
    x_back=7.0 - 1.37, y_side=3.5 - 0.7625,
    # drives ~8-15 m/s, top smashes ~25-30 m/s; a ball met below the table top cannot be hit hard
    hit_vmin=1.5, hit_vmax_low=16.0, hit_vmax_high=30.0, hit_low_z=_TZ, hit_high_z=1.5,
    elev_min=-35.0, elev_max=60.0, az_max=40.0, spin_min=-600.0, spin_max=800.0,
    sigma0=0.6, sigma1=3.5,
    # simplified toss: struck at a fixed point behind the end line and above the table
    # (Law 2.6.4); it must touch the server's own court first (2.6.3), so it is aimed down
    serve_vmin=2.0, serve_vmax=14.0, serve_elev_min=-50.0, serve_elev_max=10.0,
    serve_spin_min=-500.0, serve_spin_max=500.0,
    serve_pos_x=-(1.37 + 0.45), serve_pos_y=0.25, serve_contact_dx=0.3, serve_contact_z=_TZ + 0.25,
    toss_release=0.0, toss_apex=0.3,
    recv_pos_x=-(1.37 + 0.5), recv_pos_y=0.15,
    max_serves=1, point_time_max=30.0,
    # feet stay behind the end line; the reach covers leaning over the table
    table_z=_TZ, p_x_min=1.37,
)

SPORTS = {"badminton": BADMINTON, "tennis": TENNIS, "pickleball": PICKLEBALL, "table_tennis": TABLE_TENNIS}
