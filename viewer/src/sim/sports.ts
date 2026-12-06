// Court, ball and player constants for each racket sport (SI units, indoor, no wind); a port of
// sim/sports.py, which has the sources.
// World frame: x runs along the court (net at x=0, player 0 on x<0, player 1 on x>0), y across
// the court, z up.

export interface Sport {
  name: string;
  // court
  half: number; hw: number; net_center: number; net_post: number; post_y: number; serve_near: number; serve_far: number;
  // ball / shuttle: quadratic drag a = -drag_k |v| v; lift_k = 0.5 rho A / m for Magnus lift (0 = no spin physics)
  ball_r: number; drag_k: number; lift_k: number; e_floor: number; mu_floor: number; alpha: number; floor_stops: boolean;
  // players
  p_vmax: number; p_amax: number; jump_v: number; reach_z: number; reach_r: number; x_back: number; y_side: number;
  // rally shots
  hit_vmin: number; hit_vmax_low: number; hit_vmax_high: number; hit_low_z: number; hit_high_z: number;
  elev_min: number; elev_max: number; az_max: number; spin_min: number; spin_max: number; sigma0: number; sigma1: number;
  // serve
  serve_vmin: number; serve_vmax: number; serve_elev_min: number; serve_elev_max: number; serve_spin_min: number;
  serve_spin_max: number; serve_pos_x: number; serve_pos_y: number; serve_contact_dx: number; serve_contact_z: number;
  recv_pos_x: number; recv_pos_y: number; max_serves: number; point_time_max: number;
  // raised playing surface (table tennis): 0 = the floor is the court
  table_z: number;
  p_x_min: number;
  // serve toss, relative to the contact height; an overhead serve's contact height scales with the server
  toss_release: number; toss_apex: number; serve_overhead: boolean;
}

const DEFAULTS = { table_z: 0.0, p_x_min: 0.15, toss_release: 0.0, toss_apex: 0.0, serve_overhead: false };

const BADMINTON: Sport = {
  ...DEFAULTS,
  name: 'badminton',
  half: 6.70, hw: 2.59, net_center: 1.524, net_post: 1.55, post_y: 3.05,
  serve_near: 1.98, serve_far: 6.70,
  ball_r: 0.03, drag_k: 9.81 / 6.7 ** 2, lift_k: 0.0,
  e_floor: 0.0, mu_floor: 0.0, alpha: 0.0, floor_stops: true,
  p_vmax: 5.0, p_amax: 14.0, jump_v: 3.0, reach_z: 1.35, reach_r: 1.25,
  x_back: 2.0, y_side: 1.5,
  hit_vmin: 4.0, hit_vmax_low: 45.0, hit_vmax_high: 85.0, hit_low_z: 0.8, hit_high_z: 2.4,
  elev_min: -50.0, elev_max: 80.0, az_max: 35.0, spin_min: 0.0, spin_max: 0.0,
  sigma0: 0.6, sigma1: 3.5,
  serve_vmin: 4.0, serve_vmax: 30.0, serve_elev_min: -10.0, serve_elev_max: 60.0,
  serve_spin_min: 0.0, serve_spin_max: 0.0,
  serve_pos_x: -2.6, serve_pos_y: 0.5, serve_contact_dx: 0.35, serve_contact_z: 1.0,
  toss_release: 0.25,
  recv_pos_x: -3.0, recv_pos_y: 0.6,
  max_serves: 1, point_time_max: 30.0,
};

const A = 3.14159265 * 0.0335 ** 2;
const TENNIS: Sport = {
  ...DEFAULTS,
  name: 'tennis',
  half: 11.885, hw: 4.115, net_center: 0.914, net_post: 1.07, post_y: 5.029,
  serve_near: 0.0, serve_far: 6.40,
  ball_r: 0.0335, drag_k: 0.5 * 1.2 * 0.55 * A / 0.0577, lift_k: 0.5 * 1.2 * A / 0.0577,
  e_floor: 0.78, mu_floor: 0.5, alpha: 0.55, floor_stops: false,
  p_vmax: 6.5, p_amax: 9.0, jump_v: 0.0, reach_z: 1.0, reach_r: 1.45,
  x_back: 6.4, y_side: 3.66,
  hit_vmin: 5.0, hit_vmax_low: 30.0, hit_vmax_high: 50.0, hit_low_z: 0.5, hit_high_z: 2.2,
  elev_min: -20.0, elev_max: 50.0, az_max: 35.0, spin_min: -150.0, spin_max: 350.0,
  sigma0: 0.6, sigma1: 3.5,
  serve_vmin: 20.0, serve_vmax: 62.0, serve_elev_min: -12.0, serve_elev_max: 12.0,
  serve_spin_min: -50.0, serve_spin_max: 400.0,
  serve_pos_x: -12.185, serve_pos_y: 0.8, serve_contact_dx: 0.3, serve_contact_z: 2.75,
  toss_release: -0.85, toss_apex: 0.5, serve_overhead: true,
  recv_pos_x: -12.6, recv_pos_y: 2.6,
  max_serves: 2, point_time_max: 40.0,
};

const TA = 3.14159265 * 0.02 ** 2;
const TZ = 0.76;
const TABLE_TENNIS: Sport = {
  ...DEFAULTS,
  name: 'table_tennis',
  half: 1.37, hw: 0.7625, net_center: TZ + 0.1525, net_post: TZ + 0.1525, post_y: 0.7625 + 0.1525,
  serve_near: 0.0, serve_far: 1.37,
  ball_r: 0.02, drag_k: 0.5 * 1.2 * 0.5 * TA / 0.0027, lift_k: 0.5 * 1.2 * TA / 0.0027,
  e_floor: 0.915, mu_floor: 0.25, alpha: 2 / 3, floor_stops: false,
  p_vmax: 3.5, p_amax: 10.0, jump_v: 0.0, reach_z: 1.0, reach_r: 1.05,
  x_back: 7.0 - 1.37, y_side: 3.5 - 0.7625,
  hit_vmin: 1.5, hit_vmax_low: 16.0, hit_vmax_high: 30.0, hit_low_z: TZ, hit_high_z: 1.5,
  elev_min: -35.0, elev_max: 60.0, az_max: 40.0, spin_min: -600.0, spin_max: 800.0,
  sigma0: 0.6, sigma1: 3.5,
  serve_vmin: 2.0, serve_vmax: 14.0, serve_elev_min: -50.0, serve_elev_max: 10.0,
  serve_spin_min: -500.0, serve_spin_max: 500.0,
  serve_pos_x: -(1.37 + 0.45), serve_pos_y: 0.25, serve_contact_dx: 0.3, serve_contact_z: TZ + 0.25,
  toss_release: 0.0, toss_apex: 0.3,
  recv_pos_x: -(1.37 + 0.5), recv_pos_y: 0.15,
  max_serves: 1, point_time_max: 30.0,
  table_z: TZ, p_x_min: 1.37,
};

export const SPORTS: Record<string, Sport> = { badminton: BADMINTON, tennis: TENNIS, table_tennis: TABLE_TENNIS };
