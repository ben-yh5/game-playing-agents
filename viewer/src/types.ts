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
  | { type: 'hit'; t: number; player: number; team?: number; serve: boolean; speed: number; pos: number[]; vel?: number[]; landing?: number[]; kind: string }
  | { type: 'bounce'; t: number; pos: number[]; in: boolean }
  | { type: 'net' | 'cord' | 'fault' | 'let' | 'post' | 'wall'; t: number; pos: number[] }
  | { type: 'tackle'; t: number; player: number; pos: number[] }
  | { type: 'point'; t: number; winner: number; reason: string; score: Score }
  | { type: 'match_over'; t: number; winner: number }
  | { type: 'serve'; t: number; server: number; side: number; attempt: number; player?: number };

/** a person: a racket bot, or one player of a team bot (server/bots.py) */
export interface Body { height: number; span: number; hand: number; reaction: number; misread: number; fatigue: number; agility: number }
export interface Person { name: string; age: number; body: Body }

/** a bot: "racket" (a person, plays every racket sport) or a team sport (a club of people) */
export interface Bot {
  id?: string;               // "rand/<sport>/<seed>", "custom/<id>"; none for an unsaved copy
  kind: string;
  name: string;
  age?: number;
  body?: Body;
  players?: Person[];
  style: Record<string, number>;
}

export interface Match { ab: [string | null, string | null]; winner: number | null; score: number[] | null; status: 'waiting' | 'playing' | 'done' }

export interface Tournament {
  id: string;
  sport: string;
  created: number;
  status: 'playing' | 'done' | 'failed';
  error?: string;
  entrants: { id: string; name: string; rating: number | null; seed: number }[];
  rounds: Match[][];
  round_names: string[];
}

export interface TournamentSummary { id: string; sport: string; created: number; status: string; champion: string | null }
