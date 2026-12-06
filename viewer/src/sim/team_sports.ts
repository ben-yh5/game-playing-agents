// Pitch, court, ball and player constants for the team sports (SI units, no wind); port of
// sim/team_sports.py. Same world frame as the racket sports: x along the pitch/court (halfway
// line or net at x=0, team 0 defends x<0 and attacks +x), y across, z up.

export type TeamKind = 'soccer' | 'volleyball' | 'basketball';

export interface TeamSport {
  name: string;
  kind: TeamKind;
  n: number;               // players per side
  half: number;            // halfway line (or net) to the end line / goal line
  hw: number;              // half width
  // ball
  ball_r: number;
  drag_k: number;          // quadratic drag: a = -drag_k * |v| * v   [1/m]
  e_floor: number;
  mu_floor: number;
  alpha: number;           // I / (m r^2)
  // players
  p_r: number;             // body radius for player/player and ball/body contact
  p_vmax: number;
  p_amax: number;
  reach_r: number;         // soccer: horizontal kick reach; volleyball, basketball (block): reach sphere radius
  reach_z: number;         // soccer: highest contact (head); volleyball, basketball: reach sphere centre
  x_back: number;          // room behind the end line (volleyball)
  y_side: number;          // room beside the sideline (volleyball)
  // touches
  touch_vmin: number;
  touch_vmax_low: number;  // max launch speed for a contact at touch_low_z
  touch_vmax_high: number; // ... at touch_high_z (soccer: header; volleyball: jumping spike)
  touch_low_z: number;
  touch_high_z: number;
  elev_min: number;        // degrees
  elev_max: number;
  sigma0: number;          // aim noise (degrees) for an easy touch
  sigma1: number;          // extra aim noise at max difficulty
  touch_cool: number;      // seconds before the same player can touch again
  point_time_max: number;
  lift_k: number;
  roll_k: number;          // rolling resistance coefficient: a = roll_k * g while rolling
  // soccer
  e_wall: number;
  wall_t: number;          // tangential speed kept in a wall bounce
  goal_w: number;
  goal_h: number;
  goal_d: number;          // depth of the goal behind the line
  post_r: number;
  e_post: number;
  e_body: number;
  body_h: number;
  keeper: boolean;         // player 0 of each team is a goalkeeper
  box_x: number;           // keeper area: depth from the goal line, half width
  box_y: number;
  catch_r: number;         // soccer keeper; basketball: horizontal hands reach for a free ball
  throw_vmax: number;
  tackle_r: number;
  tackle_time: number;     // lunge + recovery; the lunge is the first TACKLE_LUNGE seconds
  tackle_speed: number;    // speed factor while recovering
  half_len: number;        // seconds of play per half (stopped clock)
  kick_form: number[][];   // kick-off formations in the team's own frame, player order
  def_form: number[][];
  // volleyball
  jump_v: number;
  net_h: number;
  p_x_min: number;         // feet stay at least this far from the net
  net_touch_x: number;     // an airborne player closer than this to the net touches it
  block_top: number;       // hands height above the feet with arms up (standing)
  standing_frac: number;   // share of the spike speed range reachable without jumping
  serve_vmin: number;
  serve_vmax: number;      // float serve
  serve_vmax_jump: number;
  serve_elev_min: number;
  serve_elev_max: number;
  serve_z: number;         // contact height of a standing serve
  serve_back: number;      // server's distance behind the end line
  // basketball (one basket at +x; x from the court centre)
  basket_x: number;        // rim centre
  rim_z: number;
  rim_r: number;           // inner radius
  rim_t: number;           // tube radius of the ring
  e_rim: number;
  board_x: number;         // backboard face
  board_w: number;
  board_z: number;         // bottom edge
  board_h: number;
  e_board: number;
  arc_r: number;           // 2-point arc radius from the rim centre ...
  arc_y: number;           // ... and the straight parts' distance from the centre line
  key_w: number;           // restricted area (key) width, free-throw line distance from the end line
  ft_x: number;
  nocharge_r: number;
  shot_vmin: number;
  shot_vmax: number;
  shot_elev_min: number;
  shot_elev_max: number;
  shot_z: number;          // release height of a standing shot (+ jump height)
  shot_sig0: number;       // execution noise as a miss at the rim (m, std): base + per metre
  shot_sig1: number;
  shot_def: number;        // noise multiplier per unit of defender pressure ...
  shot_move: number;       // ... per m/s of the shooter's run (beyond layup pace)
  hold_vmax: number;       // walking pace while holding the ball (no travelling rule instead)
  dribble_vmax: number;
  hand_z: number;          // dribble hand height
  push_v: number;          // dribble push speed
  catch_top: number;       // highest catch above the feet
  steal_r: number;
  steal_dribble: number;   // success chance of a steal attempt on a dribble / a held ball
  steal_hold: number;
  attempt_cool: number;    // after a failed steal or a block attempt
  shot_clock: number;
  game_len: number;
  game_to: number;
}

type Req = 'name' | 'kind' | 'n' | 'half' | 'hw' | 'ball_r' | 'drag_k' | 'e_floor' | 'mu_floor' | 'alpha' | 'p_r'
  | 'p_vmax' | 'p_amax' | 'reach_r' | 'reach_z' | 'x_back' | 'y_side' | 'touch_vmin' | 'touch_vmax_low' | 'touch_vmax_high'
  | 'touch_low_z' | 'touch_high_z' | 'elev_min' | 'elev_max' | 'sigma0' | 'sigma1' | 'touch_cool' | 'point_time_max';

const DEFAULTS: Omit<TeamSport, Req> = {
  lift_k: 0, roll_k: 0,
  e_wall: 0, wall_t: 1, goal_w: 0, goal_h: 0, goal_d: 0, post_r: 0, e_post: 0, e_body: 0, body_h: 0, keeper: false,
  box_x: 0, box_y: 0, catch_r: 0, throw_vmax: 0, tackle_r: 0, tackle_time: 0, tackle_speed: 0, half_len: 0,
  kick_form: [], def_form: [],
  jump_v: 0, net_h: 0, p_x_min: 0, net_touch_x: 0, block_top: 0, standing_frac: 1, serve_vmin: 0, serve_vmax: 0,
  serve_vmax_jump: 0, serve_elev_min: 0, serve_elev_max: 0, serve_z: 0, serve_back: 0,
  basket_x: 0, rim_z: 0, rim_r: 0, rim_t: 0, e_rim: 0, board_x: 0, board_w: 0, board_z: 0, board_h: 0, e_board: 0,
  arc_r: 0, arc_y: 0, key_w: 0, ft_x: 0, nocharge_r: 0, shot_vmin: 0, shot_vmax: 0, shot_elev_min: 0, shot_elev_max: 0,
  shot_z: 0, shot_sig0: 0, shot_sig1: 0, shot_def: 0, shot_move: 0, hold_vmax: 0, dribble_vmax: 0, hand_z: 0, push_v: 0,
  catch_top: 0, steal_r: 0, steal_dribble: 0, steal_hold: 0, attempt_cool: 0, shot_clock: 0, game_len: 0, game_to: 0,
};

const sport = (s: Pick<TeamSport, Req> & Partial<TeamSport>): TeamSport => ({ ...DEFAULTS, ...s });

// Soccer, futsal-like, indoors with boards all round so the ball never leaves play.
// Size-5 ball: 0.43 kg, r = 0.11 m (IFAB Law 2). Drag C_D ~0.25 at kicking speeds
// (supercritical; Goff & Carre 2009, Am. J. Phys. 77, 1020): k = 0.5*rho*C_D*A/m.
// FIFA Quality rebound test (2 m drop onto steel -> 120-165 cm): COR ~0.8 on a hard floor.
// Rolling resistance 0.05: the FIFA ball-roll test gives 4-12 m on artificial turf (~0.07-0.2);
// a hard indoor floor rolls further. Boards: COR 0.6 (assumption, no data found).
// Pitch: futsal is 40 x 20 m for 5 a side (~80 m^2 per player). Scaled by player count:
// 3v3 on 28 x 16 m with futsal goals (3 x 2 m) and keepers.
const SA = 3.14159265 * 0.11 ** 2;
export const SOCCER_3V3 = sport({
  name: 'soccer_3v3', kind: 'soccer', n: 3, half: 14.0, hw: 8.0, goal_w: 3.0, goal_h: 2.0,
  keeper: true, box_x: 4.0, box_y: 4.0,
  kick_form: [[-13.2, 0.0], [-0.45, 0.0], [-5.0, -4.0]],
  def_form: [[-13.2, 0.0], [-3.5, 1.5], [-7.0, -2.5]],
  ball_r: 0.11, drag_k: (0.5 * 1.2 * 0.25 * SA) / 0.43,
  e_floor: 0.8, mu_floor: 0.5, alpha: 2 / 3, roll_k: 0.05,
  p_r: 0.3, p_vmax: 7.0, p_amax: 6.0, reach_r: 0.75, reach_z: 2.0, x_back: 0.0, y_side: 0.0,
  // foot strikes up to ~28 m/s (hard shots), headers up to ~12 m/s
  touch_vmin: 1.0, touch_vmax_low: 28.0, touch_vmax_high: 12.0, touch_low_z: 0.5, touch_high_z: 1.7,
  elev_min: 0.0, elev_max: 60.0, sigma0: 2.0, sigma1: 8.0, touch_cool: 0.3, point_time_max: 0.0,
  e_wall: 0.6, wall_t: 0.85, goal_d: 1.0, post_r: 0.04, e_post: 0.7, e_body: 0.3, body_h: 1.8,
  catch_r: 1.1, throw_vmax: 20.0, tackle_r: 1.3, tackle_time: 0.8, tackle_speed: 0.3,
  half_len: 180.0,
});

// Beach volleyball 2v2, FIVB Official Beach Volleyball Rules 2025-2028: court 16 x 8 m, net 2.43 m
// (men), antennae at the sidelines; ball r = 0.1066 m, 260-280 g, drag C_D ~0.4 (assumption):
// terminal velocity ~18 m/s. Sand: the first floor contact ends the rally.
// Players (~1.95 m men): sand slows them (5 m/s), jump ~0.6 m (3.45 m/s), standing reach 2.6 m,
// so spikes are met at ~3.2 m; block hands to ~2.5 m standing. Spikes reach ~25-28 m/s.
const VA = 3.14159265 * 0.1066 ** 2;
export const VOLLEYBALL = sport({
  name: 'volleyball', kind: 'volleyball', n: 2, half: 8.0, hw: 4.0,
  ball_r: 0.1066, drag_k: (0.5 * 1.2 * 0.4 * VA) / 0.27, e_floor: 0.25, mu_floor: 0.6, alpha: 2 / 3,
  p_r: 0.3, p_vmax: 5.0, p_amax: 8.0, reach_r: 1.15, reach_z: 1.45, x_back: 4.0, y_side: 3.0,
  touch_vmin: 2.0, touch_vmax_low: 16.0, touch_vmax_high: 27.0, touch_low_z: 1.2, touch_high_z: 3.2,
  elev_min: -60.0, elev_max: 85.0, sigma0: 1.0, sigma1: 4.0, touch_cool: 0.3, point_time_max: 30.0,
  jump_v: 3.45, net_h: 2.43, p_x_min: 0.15, net_touch_x: 0.25, block_top: 2.5, standing_frac: 0.35,
  serve_vmin: 8.0, serve_vmax: 19.0, serve_vmax_jump: 25.0, serve_elev_min: -15.0, serve_elev_max: 40.0,
  serve_z: 2.55, serve_back: 1.0,
});

// Basketball 3x3, FIBA 3x3 rules (2022) and FIBA basket equipment (2024). Half court 15 x 11 m,
// 2-point arc 6.75 m from the rim centre (straight parts 0.90 m inside the sidelines); rim 3.05 m
// high, 0.45 m inner diameter, centre 1.575 m from the end line; backboard 1.80 x 1.05 m, lower
// edge 2.90 m, face 1.20 m inside the end line. Size-7 ball, r = 0.12 m, 0.62 kg, C_D 0.54
// (Okubo & Hubbard 2006); floor COR 0.88 (FIBA rebound test with drag), rim/board COR 0.6
// (assumptions). Shot clock 12 s, 10 minutes, first to 21; 1 point inside the arc, 2 behind.
// Players (~1.95 m): sprint 7 m/s, standing reach ~2.5 m, jump ~0.5 m (3.1 m/s take-off).
const BA = 3.14159265 * 0.12 ** 2;
export const BASKETBALL = sport({
  name: 'basketball', kind: 'basketball', n: 3, half: 5.5, hw: 7.5,
  ball_r: 0.12, drag_k: (0.5 * 1.2 * 0.54 * BA) / 0.62, e_floor: 0.88, mu_floor: 0.6, alpha: 2 / 3, roll_k: 0.03,
  p_r: 0.3, p_vmax: 7.0, p_amax: 7.0, reach_r: 0.5, reach_z: 2.45, x_back: 2.0, y_side: 2.0,
  // passes: 2-14 m/s, -30 (bounce pass) to 60 degrees (lob)
  touch_vmin: 2.0, touch_vmax_low: 14.0, touch_vmax_high: 14.0, touch_low_z: 0.0, touch_high_z: 3.0,
  elev_min: -30.0, elev_max: 60.0, sigma0: 1.0, sigma1: 4.0, touch_cool: 0.3, point_time_max: 0.0,
  e_body: 0.3, body_h: 2.0, catch_r: 0.6, jump_v: 3.1,
  basket_x: 5.5 - 1.575, rim_z: 3.05, rim_r: 0.225, rim_t: 0.009, e_rim: 0.6,
  board_x: 5.5 - 1.2, board_w: 1.8, board_z: 2.9, board_h: 1.05, e_board: 0.6,
  arc_r: 6.75, arc_y: 7.5 - 0.9, key_w: 4.9, ft_x: 5.5 - 5.8, nocharge_r: 1.25,
  shot_vmin: 4.0, shot_vmax: 12.0, shot_elev_min: 20.0, shot_elev_max: 75.0, shot_z: 2.25,
  shot_sig0: 0.06, shot_sig1: 0.014, shot_def: 1.2, shot_move: 0.25,
  hold_vmax: 1.0, dribble_vmax: 6.0, hand_z: 0.85, push_v: 3.0, catch_top: 2.5,
  steal_r: 0.8, steal_dribble: 0.06, steal_hold: 0.02, attempt_cool: 0.6,
  shot_clock: 12.0, game_len: 600.0, game_to: 21,
});

export const TEAM_SPORTS: Record<string, TeamSport> = { soccer_3v3: SOCCER_3V3, volleyball: VOLLEYBALL, basketball: BASKETBALL };
