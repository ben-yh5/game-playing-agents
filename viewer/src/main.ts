import * as THREE from 'three';
import { BallView } from './ball';
import { MODES, Rig, type Mode } from './camera';
import { Figure, type HitCue } from './figure';
import { buildHall, type HallDims } from './hall';
import { C, KEEPER_COLORS, PLAYER_COLORS, PLAYER_NAMES, v3 } from './look';
import { Playback } from './playback';
import { Sound, soundsFor } from './sound';
import { BotsPage } from './bots';
import { esc, kindOf, Store, prettySport } from './pages';
import { TournamentPage } from './tournament';
import type { Bot, Ev, Frame, Score, SportConsts } from './types';

// the sim runs in this page (a worker: src/local); ?server=ws://host:8777 uses the Python sim server
// (server/app.py) instead
const params = new URLSearchParams(location.search);
const WS_URL = params.get('server');
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

// ---------------------------------------------------------------- scene
const canvas = $<HTMLCanvasElement>('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;

const scene = new THREE.Scene();
scene.background = new THREE.Color(C.bg);
scene.fog = new THREE.Fog(C.bg, 45, 130);
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 400);

scene.add(new THREE.HemisphereLight('#ffffff', '#cfd4da', 1.9));
const sun = new THREE.DirectionalLight('#ffffff', 2.0);
sun.position.set(-10, 28, 14);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.02;
sun.shadow.radius = 6;
scene.add(sun, sun.target);

const sound = new Sound();
// audio may only start after a user gesture
for (const ev of ['pointerdown', 'keydown'] as const) window.addEventListener(ev, () => sound.start());
const ball = new BallView();
scene.add(ball.group);
const rig = new Rig(camera, canvas);

let hall: THREE.Group | null = null;
let dims: HallDims | null = null;
let figures: Figure[] = [];
let builtSport = '';
let perTeam = 1;          // players per team (1 for the racket sports)

let matchBodies: number[][] | null = null;    // [height, span, hand] per player, from the server
const bodyOf = (i: number) => {
  const b = matchBodies?.[i];
  return b ? { height: b[0], span: b[1], hand: b[2] } : undefined;
};
let matchStyles: (string | null)[] | null = null;   // per side: an evolved style in words
const styleText = (i: number) => (matchStyles?.[i] ? ` · <em>${matchStyles[i]}</em>` : '');
const bodyText = (i: number) => {
  const b = matchBodies?.[i];
  return b && b[2] !== 0 ? ` · ${Math.round(b[0] * 100)} cm${b[2] < 0 ? ' · lefty' : ''}${b[3] ? ` · ${Math.round(b[3] * 1000)} ms` : ''}` : '';
};
function build(s: SportConsts) {
  if (hall) scene.remove(hall);
  for (const f of figures) scene.remove(f.root);
  const h = buildHall(s);
  hall = h.group;
  dims = h.dims;
  scene.add(hall);
  perTeam = s.n ?? 1;
  figures = [0, 1].flatMap((t) => Array.from({ length: perTeam }, (_, j) =>
    new Figure(s.keeper && j === 0 ? KEEPER_COLORS[t] : t ? C.p1 : C.p0, s.name, bodyOf(t * perTeam + j))));
  for (const f of figures) scene.add(f.root);
  const sc = sun.shadow.camera;
  sc.left = -dims.hx - 2;
  sc.right = dims.hx + 2;
  sc.top = dims.hy + 6;
  sc.bottom = -dims.hy - 6;
  sc.near = 1;
  sc.far = 80;
  sc.updateProjectionMatrix();
  ball.setSport(s.name);
  rig.perTeam = perTeam;
  fillViews();
  builtSport = s.name;
  if (!rig.mode.startsWith('pov')) rig.setMode(rig.mode, true);    // reframe for the new court
}

function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  ball.setResolution(w, h);
}
window.addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- server link
const pb = new Playback();
let ws: WebSocket | Worker | null = null;
let sports: Record<string, SportConsts> = {};
let sport = 'badminton';
let matchSport = '';                 // sport of the match currently loaded in the viewer
let matchNames = ['Baseline bot', 'Baseline bot'];
let matchRosters: (string[] | null)[] = [null, null];     // team sports: each team's players' names
/** a team-sport player's own name (team t, slot j) */
const personName = (t: number, j: number) => matchRosters[t]?.[j] ?? null;
let initScore: Score | null = null;
let matchActive = false;
let matchStart = 0;

const loading = $('loading');
function setLoading(text: string | null, sub = '') {
  loading.classList.toggle('hidden', text === null);
  if (text !== null) {
    $('loadingText').textContent = text;
    $('loadingSub').textContent = sub;
  }
}

let toastTimer = 0;
function toast(msg: string) {
  const t = $('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (t.style.display = 'none'), 6000);
}

function send(o: object) {
  if (ws instanceof Worker) ws.postMessage(o);
  else if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(o));
}

function connect() {
  if (!WS_URL) {
    ws = new Worker(new URL('./local/worker.ts', import.meta.url), { type: 'module' });
    ws.onmessage = (e) => onMessage(e.data);
    return;
  }
  setLoading('Connecting to the sim server…', `${WS_URL} — start it with: uv run python -m server.app`);
  ws = new WebSocket(WS_URL);
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = () => {
    matchActive = false;
    pb.pending = false;
    setTimeout(connect, 1500);
  };
}

// ---------------------------------------------------------------- pages: #/<sport>/<live|tournament|bots>
const PAGES = ['live', 'tournament', 'bots'] as const;
type PageName = (typeof PAGES)[number];
const pageLabel = (p: PageName) => (p === 'live' ? 'Live' : p === 'tournament' ? 'Tournament' : kindOf(sport) === 'racket' ? 'Your bots' : 'Your teams');
const SPORT_ORDER = ['badminton', 'tennis', 'table_tennis', 'soccer_3v3', 'volleyball', 'basketball'];
function parseRoute() {
  const m = location.hash.match(/^#\/([a-z0-9_]+)\/([a-z]+)$/);
  const page = (PAGES as readonly string[]).includes(m?.[2] ?? '') ? (m![2] as PageName) : 'live';
  return { s: m?.[1] ?? sport, page };
}
const liveMode = () => parseRoute().page === 'live';
const go = (s: string, page: PageName) => (location.hash = `#/${s}/${page}`);

const store = new Store((o) => send(o));
type Wanted = { ids?: [string, string]; replay?: { id: string; round: number; match: number } };
let queued: Wanted | null = null;
// a page asked to watch a match: show it on Live
const watch = (s: string, what: Wanted) => {
  queued = what;
  matchSport = '';                     // force a new match even if the sport is unchanged
  go(s, 'live');
  route();
};
// a page asked to edit a bot: open it on Your bots
const edit = (s: string, bot: Bot) => {
  go(s, 'bots');
  route();
  pages.bots.open(bot);
};
const pages = {
  tournament: new TournamentPage($('tournamentPage'), store, watch, edit),
  bots: new BotsPage($('botsPage'), store, watch, edit),
};

function fillNav() {
  const order = SPORT_ORDER.filter((s) => s in sports).concat(Object.keys(sports).filter((s) => !SPORT_ORDER.includes(s)));
  const page = parseRoute().page;
  $('sports').innerHTML = order.map((s) => `<a href="#/${s}/${page}" class="${s === sport ? 'on' : ''}">${prettySport(s)}</a>`).join('');
  $('tabs').innerHTML = PAGES.map((p) => `<a href="#/${sport}/${p}" class="${p === page ? 'on' : ''}">${pageLabel(p)}</a>`).join('');
}

function route() {
  const { s, page } = parseRoute();
  if (!Object.keys(sports).length) return;       // wait for the server's sport list
  if (!(s in sports)) return go(sport, page);
  if (s !== sport) {
    sport = s;
    matchSport = '';
  }
  document.body.dataset.page = page;
  fillNav();
  for (const [name, pg] of Object.entries(pages)) pg.show(sport, name === page);
  if (page === 'live' && matchSport !== sport) startMatch();   // compile/load a sport only when it is watched
}
window.addEventListener('hashchange', route);

// ---------------------------------------------------------------- the match on Live
let matchBots: (Bot | null)[] = [null, null];
let matchReplay: { id: string; stage: string } | null = null;

/** a match someone asked for, else an even pair of random bots the server picks */
function startMatch() {
  const want = queued;
  queued = null;
  matchSport = sport;
  pb.reset();
  matchActive = false;
  $('muCaption').textContent = '';
  setLoading('Warming up the physics…', 'JAX compiles the simulator on first use (a few seconds)');
  if (want?.replay) send({ type: 'replay', ...want.replay });
  else send({ type: 'match', sport, agents: want?.ids });
}
$('muNext').onclick = () => startMatch();

/** who is playing, their ratings, and buttons to open either side in the editor */
function showMatchup(ratings: (number | null)[]) {
  const who = (i: number) => `<i class="chip c${i}"></i>${esc(matchNames[i].split(' · ')[0])}${ratings[i] ? ` <small>${ratings[i]}</small>` : ''}`;
  $('muCaption').innerHTML = `${matchReplay ? `<div class="muted small">${esc(matchReplay.stage)} · replay</div>` : ''}${who(0)} <span class="muted">vs</span> ${who(1)}`;
  $('muEdit').innerHTML = matchBots.map((b, i) => (b ? `<button data-i="${i}">Edit ${esc(b.name.split(' ')[0])}</button>` : '')).join('')
    + (matchReplay ? `<a href="#/${sport}/tournament">Back to the bracket</a>` : '');
  for (const b of $('muEdit').querySelectorAll<HTMLButtonElement>('[data-i]')) b.onclick = () => edit(sport, matchBots[Number(b.dataset.i)]!);
}

function onMessage(m: any) {
  switch (m.type) {
    case 'hello':
      sports = m.sports;
      // team sports have no table
      for (const v of Object.values(sports)) v.table_z ??= 0;
      matchSport = '';
      send({ type: 'bots' });
      route();
      break;
    case 'match':
      initScore = m.score;
      matchNames = m.names ?? matchNames;
      matchRosters = m.rosters ?? [null, null];
      matchBodies = m.bodies ?? null;
      matchStyles = m.styles ?? null;
      matchBots = m.bots ?? [null, null];
      matchReplay = m.replay ? { id: m.replay.id, stage: m.replay.stage } : null;
      build(sports[m.sport]);            // figures are sized to this match's players
      showMatchup(m.ratings ?? [null, null]);
      matchActive = true;
      break;
    case 'frames':
      pb.pending = false;
      if (!pb.started && m.frames.length) matchStart = m.frames[0].t;
      pb.add(m.frames as Frame[], m.events as Ev[]);
      setLoading(null);
      break;
    case 'bots':
      store.bots = m.bots;
      store.changed();
      break;
    case 'bot_saved':
      toast(`Saved ${m.bot.name}`);
      break;
    case 'bot':                          // a bot to edit (a copy unless it is yours)
      edit(sport, m.bot);
      break;
    case 'tournaments':
      store.lists.set(m.sport, m.list);
      store.changed();
      break;
    case 'tournament':
      store.gotTournament(m.t);
      break;
    case 'tournament_deleted':
      store.dropTournament(m.id, m.sport);
      break;
    case 'error':
      pb.pending = false;
      setLoading(null);
      toast(m.message);
      break;
  }
}

// ---------------------------------------------------------------- UI controls
const playBtn = $('play');
function setPlaying(p: boolean) {
  pb.playing = p;
  playBtn.textContent = p ? '❚❚' : '▶';
}
playBtn.onclick = () => setPlaying(!pb.playing);

const SPEEDS = [0.1, 0.5, 1, 2, 8];
const speedBtns = SPEEDS.map((s) => {
  const b = document.createElement('button');
  b.textContent = s === 0.1 ? 'slo-mo' : `${s}×`;
  b.onclick = () => {
    pb.speed = s;
    speedBtns.forEach((x) => x.classList.toggle('on', x === b));
  };
  $('speeds').appendChild(b);
  return b;
});
speedBtns[SPEEDS.indexOf(1)].classList.add('on');

// View menu: the camera views, then every player's eyes (one entry per player)
const viewSel = $<HTMLSelectElement>('view');
function povLabel(t: number, j: number) {
  const who = matchNames[t]?.split(' · ')[0];
  if (perTeam === 1) return who ?? PLAYER_NAMES[t];
  const keeper = sports[sport]?.keeper && j === 0;
  const name = personName(t, j);
  return `${PLAYER_NAMES[t]} ${name ?? (keeper ? 'keeper' : `player ${j + 1}`)}${name && keeper ? ' (keeper)' : ''}`;
}
function fillViews() {
  const cams = MODES.filter((m) => !m.mode.startsWith('pov'))
    .map((m) => `<option value="${m.mode}">${m.label}</option>`).join('');
  const eyes = [0, 1].flatMap((t) => Array.from({ length: perTeam }, (_, j) =>
    `<option value="pov:${t}:${j}">${povLabel(t, j)}</option>`)).join('');
  viewSel.innerHTML = `${cams}<optgroup label="Player's eyes">${eyes}</optgroup>`;
  syncView();
}
function syncView() {
  const m = rig.mode;
  viewSel.value = m === 'pov0' || m === 'pov1' ? `pov:${m === 'pov1' ? 1 : 0}:${rig.povIdx[m === 'pov1' ? 1 : 0]}` : m;
}
viewSel.onchange = () => {
  const v = viewSel.value;
  if (v.startsWith('pov:')) {
    const [, t, j] = v.split(':').map(Number);
    rig.setPov(t, j);
  } else {
    rig.setMode(v as Mode);
  }
  viewSel.blur();               // so number keys and WASD go back to the camera
};
rig.onModeChange = () => syncView();
rig.onPovChange = (t, j) => {
  syncView();
  if (perTeam > 1) toast(`${povLabel(t, j)}'s eyes`);
};
fillViews();

// on-screen camera buttons; holding one repeats it
for (const b of document.querySelectorAll<HTMLButtonElement>('#nav [data-nav]')) {
  const [kind, amt] = b.dataset.nav!.split(':');
  let timer = 0;
  const fire = () => rig.nudge(kind as 'zoom' | 'yaw' | 'pitch', Number(amt));
  const stop = () => clearInterval(timer);
  b.addEventListener('pointerdown', () => {
    fire();
    timer = window.setInterval(fire, 160);
  });
  b.addEventListener('pointerup', stop);
  b.addEventListener('pointerleave', stop);
}
$('helpBtn').onclick = () => $('help').classList.toggle('open');

const soundBtn = $('sound');
function setSound(on: boolean) {
  sound.setEnabled(on);
  soundBtn.textContent = on ? 'Sound on' : 'Sound off';
  soundBtn.classList.toggle('on', on);
}
soundBtn.onclick = () => setSound(!sound.enabled);
window.addEventListener('keydown', (e) => {
  if (e.key.toLowerCase() === 'm' && !(document.activeElement instanceof HTMLSelectElement)) setSound(!sound.enabled);
});
setSound(true);
rig.setMode('free', true);

const scrub = $<HTMLInputElement>('scrub');
let scrubbing = false;
scrub.addEventListener('pointerdown', () => (scrubbing = true));
scrub.addEventListener('pointerup', () => (scrubbing = false));
scrub.addEventListener('input', () => {
  pb.T = Number(scrub.value);
});
$('live').onclick = () => (pb.T = pb.head);

let bigBall = true;
$<HTMLInputElement>('bigBall').onchange = (e) => (bigBall = (e.target as HTMLInputElement).checked);
$<HTMLInputElement>('trail').onchange = (e) => (ball.showTrail = (e.target as HTMLInputElement).checked);



window.addEventListener('keydown', (e) => {
  if (document.activeElement instanceof HTMLSelectElement) return;
  if (e.key === ' ') {
    e.preventDefault();
    setPlaying(!pb.playing);
  } else if (e.key === 'ArrowLeft') pb.T = Math.max(pb.oldest, pb.T - 3);
  else if (e.key === 'ArrowRight') pb.T = Math.min(pb.head, pb.T + 3);
});

// ---------------------------------------------------------------- per-frame view logic
const REASON_TEXT: Record<string, string> = {
  winner: 'Winner',
  out: 'Out',
  net: 'Into the net',
  double_fault: 'Double fault',
  timeout: 'Rally timed out',
  volley: 'Hit before the bounce',
  goal: 'Goal',
  half_time: 'Half time',
  full_time: 'Full time',
  dropped: 'Ball down',
  four_hits: 'Four hits',
  double_hit: 'Double contact',
  net_touch: 'Net touch',
  antenna: 'Outside the antenna',
  one_point: '1 point',
  two_points: '2 points',
  shot_clock: 'Shot clock violation',
  not_cleared: 'Not taken behind the arc',
};
const isTeam = () => !!sports[builtSport]?.kind;

function scoreAt(T: number): Score | null {
  return pb.lastBefore('point', T)?.score ?? initScore;
}

const mmss = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

/** basketball: points, the game clock counting down from 10:00 (or overtime) and the shot clock */
function renderHoopsScore(sc: Score, clk: number | undefined, shot: number | undefined) {
  const sp = sports[builtSport];
  const rows = [0, 1]
    .map((i) => `<tr><td class="name"><i class="chip c${i}"></i>${PLAYER_NAMES[i]} <small>${matchNames[i]}${perTeam === 1 ? bodyText(i) : ''}${styleText(i)}</small></td><td class="pts">${sc.points[i]}</td></tr>`)
    .join('');
  const game = sc.ot ? 'overtime' : clk !== undefined ? mmss(Math.max(0, (sp.game_len ?? 600) - clk)) : '';
  const shotClock = shot !== undefined ? `<span class="shot-clock${shot < 4 ? ' low' : ''}">${Math.ceil(shot)}</span>` : '';
  const html = `<table><tr><th></th><th>points</th></tr>${rows}<tr><td class="name" colspan="2"><small>${game}</small>${shotClock}</td></tr></table>`;
  const el = $('score');
  if (el.innerHTML !== html) el.innerHTML = html;
}

function renderTeamScore(T: number, sc: Score, clk: number | undefined) {
  const sp = sports[builtSport];
  const server = pb.lastBefore('serve', T)?.server ?? sc.server;
  const soccer = sp.kind === 'soccer';
  const clock = soccer && clk !== undefined
    ? `<tr><td class="name" colspan="3"><small>${sc.half ? '2nd' : '1st'} half · ${Math.floor(clk / 60)}:${String(Math.floor(clk % 60)).padStart(2, '0')}</small></td></tr>`
    : '';
  const head = soccer ? '<tr><th></th><th>goals</th></tr>' : '<tr><th></th><th>sets</th><th>points</th></tr>';
  const rows = [0, 1]
    .map(
      (i) => `<tr><td class="name"><i class="chip c${i}"></i>${PLAYER_NAMES[i]} <small>${matchNames[i]}${perTeam === 1 ? bodyText(i) : ''}${styleText(i)}</small>${
        !soccer && server === i ? '<span class="serve-dot" title="serving"></span>' : ''
      }</td>${soccer ? '' : `<td class="num">${sc.sets?.[i] ?? 0}</td>`}<td class="pts">${sc.points[i]}</td></tr>`,
    )
    .join('');
  const html = `<table>${head}${rows}${clock}</table>`;
  const el = $('score');
  if (el.innerHTML !== html) el.innerHTML = html;
}

function renderScore(T: number, clk?: number, shot?: number) {
  const sc = scoreAt(T);
  if (!sc) return;
  if (sports[builtSport]?.kind === 'basketball') return renderHoopsScore(sc, clk, shot);
  if (isTeam()) return renderTeamScore(T, sc, clk);
  const server = pb.lastBefore('serve', T)?.server ?? sc.server;
  const tennis = sport === 'tennis';
  const head = `<tr><th></th>${tennis ? '<th>sets</th>' : ''}<th>games</th><th>${sc.tiebreak ? 'tiebreak' : 'points'}</th></tr>`;
  const rows = [0, 1]
    .map(
      (i) => `<tr><td class="name"><i class="chip c${i}"></i>${PLAYER_NAMES[i]} <small>${matchNames[i]}${perTeam === 1 ? bodyText(i) : ''}${styleText(i)}</small>${
        server === i ? '<span class="serve-dot" title="serving"></span>' : ''
      }</td>${tennis ? `<td class="num">${sc.sets?.[i] ?? 0}</td>` : ''}<td class="num">${sc.games[i]}</td><td class="pts">${sc.points[i]}</td></tr>`,
    )
    .join('');
  const html = `<table>${head}${rows}</table>`;
  const el = $('score');
  if (el.innerHTML !== html) el.innerHTML = html;
}

function renderBanner(T: number) {
  let html = '';
  const over = pb.between(T - 5, T).filter((e) => e.type === 'match_over').pop();
  const pt = pb.between(T - 2.6, T).filter((e) => e.type === 'point').pop();
  const fl = pb.between(T - 1.4, T).filter((e) => e.type === 'fault' || e.type === 'let').pop();
  if (over && over.type === 'match_over') {
    const res = over.winner === 2 ? 'A draw' : `${PLAYER_NAMES[over.winner]} wins the match`;
    html = `<div class="b">${res}<small>next match starting</small></div>`;
  } else if (pt && pt.type === 'point') {
    const made = pt.reason === 'goal' || pt.reason === 'one_point' || pt.reason === 'two_points';
    const who = made ? `${PLAYER_NAMES[pt.winner]} scores`
      : pt.winner === 2 ? (isTeam() ? `${pt.score.points.join(' – ')}` : 'no point') : `point ${PLAYER_NAMES[pt.winner]}`;
    // table tennis has one serve, so its only service fault ends the point
    const oneServe = sport === 'table_tennis';
    const reason = oneServe && pt.reason === 'double_fault' ? 'Fault' : REASON_TEXT[pt.reason] ?? pt.reason;
    html = `<div class="b">${reason}<small>${who}</small></div>`;
  } else if (fl) {
    html = `<div class="b">${fl.type === 'fault' ? 'Fault' : 'Let'}<small>${fl.type === 'fault' ? 'second serve' : 'replay the serve'}</small></div>`;
  }
  const el = $('banner');
  if (el.innerHTML !== html) el.innerHTML = html;
}

const labelEls = new Map<number, HTMLDivElement>();
function renderLabels(T: number, playerPos: THREE.Vector3[]) {
  const live = new Set<number>();
  const hits = pb.between(T - 1.3, T);
  const w = window.innerWidth;
  const h = window.innerHeight;
  for (const e of hits) {
    if (e.type !== 'hit') continue;
    const id = Math.round(e.t * 1000) * 8 + e.player;
    live.add(id);
    let el = labelEls.get(id);
    if (!el) {
      el = document.createElement('div');
      el.className = 'label';
      el.style.borderLeftColor = PLAYER_COLORS[e.team ?? e.player];
      // team sports: who did it (first name), when the team has named players
      const who = perTeam > 1 ? personName(Math.floor(e.player / perTeam), e.player % perTeam)?.split(' ')[0] : null;
      el.innerHTML = `${who ? `<b>${who}</b> ` : ''}${e.kind}<small>${Math.round(e.speed * 3.6)} km/h</small>`;
      $('labels').appendChild(el);
      labelEls.set(id, el);
    }
    const age = T - e.t;
    const p = playerPos[e.player].clone();
    p.y += 2.5;
    p.project(camera);
    const visible = p.z < 1;
    const x = ((p.x + 1) / 2) * w;
    const y = ((1 - p.y) / 2) * h - age * 30;
    const pop = age < 0.12 ? 0.9 + (age / 0.12) * 0.1 : 1;
    el.style.opacity = visible ? String(Math.max(0, Math.min(1, (1.3 - age) / 0.4))) : '0';
    el.style.transform = `translate(${x}px, ${y}px) translate(-50%, -100%) scale(${pop})`;
  }
  for (const [id, el] of labelEls)
    if (!live.has(id)) {
      el.remove();
      labelEls.delete(id);
    }
}

/** The swing a player is in (or about to start): the nearer of its next and last hit. */
function cueFor(i: number, T: number): HitCue | null {
  // (a racket stroke winds up early: a tennis serve a second before contact)
  const next = pb.firstAfter('hit', T, (e) => e.player === i && e.t - T < (isTeam() ? 0.6 : 1.0));
  let prev: Extract<Ev, { type: 'hit' }> | null = null;
  for (let k = pb.events.length - 1; k >= 0; k--) {
    const e = pb.events[k];
    if (e.t < T - 0.8) break;
    if (e.t <= T && e.type === 'hit' && e.player === i) {
      prev = e;
      break;
    }
  }
  const e = next && (!prev || next.t - T < T - prev.t) ? next : prev;
  if (!e && isTeam()) {
    // a tackle that missed the ball still lunges
    const tk = pb.between(T - 0.7, T + 0.1).filter((x) => x.type === 'tackle' && x.player === i).pop();
    if (tk && tk.type === 'tackle') return { dt: tk.t - T, pos: v3(tk.pos[0], tk.pos[1], 0.11), serve: false, kind: 'lunge' };
  }
  return e ? { dt: e.t - T, pos: v3(e.pos[0], e.pos[1], e.pos[2]), serve: e.serve, kind: e.kind,
    vel: e.vel ? v3(e.vel[0], e.vel[1], e.vel[2]) : undefined } : null;
}

let soundT = 0;

function eventSounds(from: number, to: number) {
  const kit = soundsFor(builtSport);
  for (const e of pb.between(from, to)) {
    const kind = e.type as string;
    const pos = 'pos' in e ? v3(e.pos[0], e.pos[1], e.pos[2]) : new THREE.Vector3();
    if (kind === 'hit' || kind === 'kick' || kind === 'touch') {
      const speed = (e as { speed?: number }).speed ?? 10;
      sound.play(kind === 'kick' ? 'kick' : kit.hit, pos, Math.min(1.3, 0.35 + speed / 40), 1);
    } else if (kind === 'bounce') {
      const name = builtSport === 'table_tennis' && (e as { pos: number[] }).pos[2] < 0.5 ? 'ttFloor' : kit.bounce;
      sound.play(name, pos, 0.7);
    } else if (kind === 'net' || kind === 'cord') {
      sound.play(kind, pos, 0.8);
    } else if ((kind === 'post' || kind === 'wall') && builtSport === 'basketball') {
      sound.play(kind === 'post' ? 'rim' : 'board', pos, 0.8);
    }
  }
}

const tmpBall = new THREE.Vector3();
const tmpVel = new THREE.Vector3();
const clock = new THREE.Clock();
let elapsed = 0;

function frame() {
  const dt = Math.min(clock.getDelta(), 0.1);
  elapsed += dt;
  // the match only plays while the Watch page is on screen: no playback, no simulation otherwise
  const watching = liveMode() && !document.hidden;
  if (watching) pb.advance(dt);
  if (watching && matchActive && pb.needMore()) {
    pb.pending = true;
    send({ type: 'pull', n: 120 });
  }

  const T = pb.T;
  const s = pb.started ? pb.sample(T) : null;
  const sp = sports[builtSport];
  const playerPos = figures.map((_, i) => new THREE.Vector3(i < perTeam ? -3 : 3, 0, 0));
  if (s && sp && figures.length && s.p.length === figures.length) {
    v3(s.b[0], s.b[1], s.b[2], tmpBall);
    v3(s.bv[0], s.bv[1], s.bv[2], tmpVel);
    figures.forEach((_, i) => {
      const p = s.p[i];
      v3(p[0], p[1], p[2], playerPos[i]);
    });
    // sounds for whatever the playhead just passed (not while scrubbing or at high speed)
    const dT = T - soundT;
    if (pb.playing && dT > 0 && dT < 0.5 && pb.speed <= 2) eventSounds(soundT, T);
    soundT = T;
    sound.setListener(camera);

    if (sp.kind) {
      // team sports: face the ball, or the way you're running when going fast
      figures.forEach((f, i) => {
        const p = s.p[i];
        const vel = v3(p[3], p[4], 0);
        const hoops = sp.kind === 'basketball';
        // a basketball handler looks at the basket, not at the ball he is dribbling
        const look = hoops && s.hold === i ? v3(sp.basket_x!, 0, 0) : tmpBall.clone();
        let face = vel.length() > 2.5 ? playerPos[i].clone().addScaledVector(vel, 2) : look;
        // a kicker turns into the kick as it comes: shoulders toward where the ball is going
        const cue = cueFor(i, T);
        if (cue?.vel && sp.kind === 'soccer' && cue.dt > -0.15 && cue.dt < 0.4 && Math.hypot(cue.vel.x, cue.vel.z) > 1)
          face = playerPos[i].clone().add(cue.vel.clone().setY(0).normalize().multiplyScalar(2));
        f.updateTeam(dt, playerPos[i], vel, face, cue, {
          hold: s.hold === i && !(hoops && s.dr) ? tmpBall.clone() : null,
          keeper: !!sp.keeper && i % perTeam === 0,
          volley: sp.kind === 'volleyball',
          hoops,
          dribble: hoops && s.hold === i && s.dr ? tmpBall.clone() : null,
        });
      });
    } else {
      for (const i of [0, 1]) {
        const p = s.p[i];
        const vel = v3(p[3], p[4], 0);
        // the server holds the ball in its free hand until the toss is near
        const srv = pb.lastBefore('serve', T)?.server;
        const hold = s.ph === 0 && srv === i && tmpBall.distanceTo(playerPos[i]) < 1.6 && tmpVel.length() < 0.5 ? tmpBall : null;
        figures[i].update(dt, playerPos[i], vel, playerPos[1 - i], cueFor(i, T), builtSport, hold);
      }
    }

    // trail since the last serve
    const tServe = pb.lastBefore('serve', T)?.t ?? -Infinity;
    const trail: THREE.Vector3[] = [];
    if (s.ph !== 0) {
      for (let k = 0; k < 36; k++) {
        const tk = T - k * 0.018;
        if (tk < tServe || tk < pb.oldest) break;
        const sk = pb.sample(tk);
        if (sk) trail.push(v3(sk.b[0], sk.b[1], sk.b[2]));
      }
    }
    const flying = s.ph === 1 && tmpVel.length() > 2;
    // height of the surface under (x, y): the table top, or the floor
    const surf = (x: number, y: number) => (Math.abs(x) <= sp.half && Math.abs(y) <= sp.hw ? sp.table_z : 0);
    const pred = flying && sp.kind !== 'soccer' && sp.kind !== 'basketball' ? v3(s.pred[0], s.pred[1], surf(s.pred[0], s.pred[1])) : null;
    ball.big = bigBall && !rig.mode.startsWith('pov');   // true size up close
    ball.update(tmpBall, tmpVel, trail, pred, elapsed);
    const marks = pb
      .between(T - 3, T)
      .filter((e) => e.type === 'bounce')
      .filter(() => sp.kind !== 'basketball')        // no marks for every dribble
      .slice(-14)
      .map((e) => ({
        pos: v3(e.pos[0], e.pos[1], e.pos[2] > sp.table_z ? sp.table_z : 0),
        age: T - e.t,
        inside: (e as { in: boolean }).in,
      }));
    ball.setMarks(marks);

    renderScore(T, s.clk, s.sc);
    renderBanner(T);
  }

  if (sp && dims) rig.update(dt, { sport: sp, dims, players: playerPos, ball: tmpBall, figures, live: s?.ph === 1 });
  renderLabels(T, playerPos);

  if (!scrubbing && pb.started) {
    scrub.min = String(pb.oldest);
    scrub.max = String(pb.head);
    scrub.value = String(T);
  }
  if (pb.started) {
    const secs = Math.max(0, T - matchStart);
    $('clock').textContent = `${Math.floor(secs / 60)}:${(secs % 60).toFixed(1).padStart(4, '0')}`;
  }

  if (liveMode()) renderer.render(scene, camera);     // nothing to draw behind the other pages
  requestAnimationFrame(frame);
}

connect();
route();
requestAnimationFrame(frame);
