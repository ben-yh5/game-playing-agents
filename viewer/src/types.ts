// Shapes of the messages sent by server/app.py.

export interface SportConsts {
  name: string;
  half: number;
  hw: number;
  net_center: number;
  net_post: number;
  post_y: number;
  serve_near: number;
  serve_far: number;
  kitchen: number;     // non-volley zone depth (0 = none)
  table_z: number;     // height of a raised playing surface (0 = the floor is the court)
  ball_r: number;
  reach_z: number;
  reach_r: number;
  x_back: number;
  y_side: number;
  // team sports (soccer_3v3, volleyball, basketball) only
  kind?: 'soccer' | 'volleyball' | 'basketball';
  n?: number;            // players per team
  keeper?: boolean;      // player 0 of each team keeps goal
  goal_w?: number;
  goal_h?: number;
  goal_d?: number;
  post_r?: number;
  box_x?: number;
  box_y?: number;
  net_h?: number;
  // basketball: rim centre x, rim, backboard, 2-point arc, key, free-throw line, no-charge semicircle
  basket_x?: number;
  rim_z?: number;
  rim_r?: number;
  rim_t?: number;
  board_x?: number;
  board_w?: number;
  board_z?: number;
  board_h?: number;
  arc_r?: number;
  arc_y?: number;
  key_w?: number;
  ft_x?: number;
  nocharge_r?: number;
  shot_clock?: number;
  game_len?: number;
}

export interface Frame {
  t: number;
  b: number[];        // ball xyz (sim frame)
  bv: number[];
  bs: number[];
  ph: number;         // 0 serve, 1 rally, 2 point over, 3 fault pause
  p: number[][];      // per player [x, y, z, vx, vy, swing]
  pred: number[];     // predicted landing x, y, seconds
  hold?: number;      // team sports: keeper holding the ball, or the basketball handler (-1 none)
  clk?: number;       // soccer, basketball: match clock (s)
  sc?: number;        // basketball: shot clock (s)
  dr?: boolean;       // basketball: the handler is dribbling
}

export interface Score {
  points: string[];
  games: number[];
  sets: number[] | null;
  server: number;
  winner: number | null;
  tiebreak?: boolean;
  half?: number;      // soccer
  ot?: boolean;       // basketball: overtime
}

export type Ev =
  | { type: 'hit'; t: number; player: number; team?: number; serve: boolean; speed: number; pos: number[]; landing?: number[]; kind: string }
  | { type: 'bounce'; t: number; pos: number[]; in: boolean }
  | { type: 'net' | 'cord' | 'fault' | 'let' | 'post' | 'wall'; t: number; pos: number[] }
  | { type: 'tackle'; t: number; player: number; pos: number[] }
  | { type: 'point'; t: number; winner: number; reason: string; score: Score }
  | { type: 'match_over'; t: number; winner: number }
  | { type: 'serve'; t: number; server: number; side: number; attempt: number; player?: number };

export interface EvoPlayer {
  id: number;
  name: string;
  rank: number;
  score: number;
  diff: number;
  born: number;
  parents: number[];
  lineage?: number;
  style?: number[];
  body?: number[][];
  roster?: string[];        // team sports: the team's players' names
}

export interface SeasonRow {
  season: number;
  wall: number;
  champion: { id: number; name: string; age: number; score: number };
  champ_vs_bot: number;
  champ_vs_hof: number | null;
  hits_per_point: number;
  reasons: Record<string, number>;
  diversity: number;
  mean_age: number;
  best_newcomer_rank: number | null;
  pop_vs_season1?: number;
  top10_vs_bot?: number;
  lineages?: Record<string, number>;
  lineage_names?: Record<string, string>;
  cfg?: Record<string, number>;
  // style tournaments: trait names, then the population's, top 10%'s and champion's styles
  style_names?: string[];
  mean_style?: number[];
  top10_style?: number[];
  champion_style?: number[];
  mean_fatigue?: number | null;
}

/** a style tournament, as the server summarizes it */
export interface Run {
  name: string;
  sport: string;
  meta: Record<string, unknown>;
  seasons?: SeasonRow[];
  standings?: { season: number; players: EvoPlayer[] };
  status?: 'running' | 'finished' | 'stopped' | 'paused';
  segments?: { from: number; to: number; started: string; config: Record<string, unknown>; code?: string }[];
  progress?: { done: number; total: number; wall: number; eta: number | null };
}

/** one season in full: its row plus every player and the champion's results vs past champions */
export interface SeasonData extends SeasonRow {
  players: EvoPlayer[];
  vs_hof?: { season: number; id: number; win: number }[];
}

/** a player made on the site; plays any racket sport */
export interface CustomPlayer {
  id: string;
  name: string;
  age: number;
  body: { height: number; span: number; hand: number; reaction: number; misread: number; fatigue: number };
  style: Record<string, number>;
}
