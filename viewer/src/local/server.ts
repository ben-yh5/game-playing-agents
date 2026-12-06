// The sim server, in the browser: answers the same messages as server/app.py (its docstring has the
// protocol), so the viewer works the same against either. Runs in a worker (worker.ts).
import { DT, FRAME_EVERY } from '../sim/env';
import { SPORTS } from '../sim/sports';
import { TEAM_SPORTS } from '../sim/team_sports';
import type { Bot } from '../types';
import * as B from './bots';
import { Session, type Advancing } from './session';
import { TeamSession } from './team_session';
import * as T from './tournament';

const make: T.MakeSession = (sport, ids, bots, seed) =>
  new (B.is_team(sport) ? TeamSession : Session)(sport, ids, bots, seed);

/** Two random bots (the Python server picks an evenly rated pair from its pool; there is none here). */
const random_pair = (sport: string) => [0, 1].map(() => `rand/${sport}/${1 + Math.floor(Math.random() * 1e9)}`);

const tick = () => new Promise<void>((r) => setTimeout(r, 0));

export class LocalServer {
  private session: Advancing | null = null;
  private deleted = new Set<string>();     // tournaments deleted while playing: they stop where they are

  constructor(private send: (o: object) => void) {
    send({ type: 'hello', sports: { ...SPORTS, ...TEAM_SPORTS }, frame_dt: DT * FRAME_EVERY });
    // finish any tournament cut short when its page was closed (one page at a time plays each)
    T.all().then((ts) => ts.filter((t) => t.status === 'playing').forEach((t) => this.run(t)));
  }

  private queue = Promise.resolve();

  /** One message at a time, in order (some wait on storage). */
  handle(msg: any) {
    this.queue = this.queue.then(() => this.answer(msg));
  }

  private async answer(msg: any) {
    try {
      await this.dispatch(msg);
    } catch (e) {
      // a bad request is reported and the link stays up; anything else is a bug, so also log it
      if (!(e instanceof B.BadRequest)) console.error(e);
      this.send({ type: 'error', message: e instanceof B.BadRequest ? e.message : `${(e as Error).name}: ${(e as Error).message}` });
    }
  }

  private async dispatch(msg: any) {
    const send = this.send;
    switch (msg.type) {
      case 'match': {
        const sport = String(msg.sport);
        const ids: string[] = msg.agents?.length ? msg.agents.map(String) : random_pair(sport);
        const bots = await Promise.all(ids.map((a) => (a === 'scripted' ? null : B.resolve(a, sport))));
        const seed = Number.isInteger(msg.seed) ? msg.seed : Math.floor(Math.random() * 2 ** 31);
        this.session = make(sport, ids, bots as Bot[], seed);
        send({ type: 'match', ...this.session.match_info(), ratings: [null, null] });
        break;
      }
      case 'pull':
        if (this.session) {
          const [frames, events] = this.session.advance(Number(msg.n ?? 60));
          send({ type: 'frames', frames, events });
        }
        break;
      case 'replay': {
        const t = await T.load(String(msg.id));
        const r = Number(msg.round), j = Number(msg.match);
        const m = t.rounds[r]?.[j];
        if (m?.end === undefined) throw new B.BadRequest('that match has not been played');
        const ids = m.ab as string[];
        this.session = new T.Replay(make(t.sport, ids, ids.map((i) => t.bots[i]), m.seed), m.end + T.TAIL);
        send({ type: 'match', ...this.session.match_info(), ratings: [null, null],
          replay: { id: t.id, round: r, match: j, stage: t.round_names[r] } });
        break;
      }
      case 'bots':
        send({ type: 'bots', bots: await B.all_bots() });
        break;
      case 'bot':
        send({ type: 'bot', bot: await B.resolve(String(msg.id), msg.sport) });
        break;
      case 'save_bot':
        send({ type: 'bot_saved', bot: await B.save(msg.bot ?? {}) });
        send({ type: 'bots', bots: await B.all_bots() });
        break;
      case 'delete_bot':
        await B.remove(String(msg.id ?? ''));
        send({ type: 'bots', bots: await B.all_bots() });
        break;
      case 'tournaments':
        send({ type: 'tournaments', sport: msg.sport, list: await T.listing(msg.sport) });
        break;
      case 'tournament':
        send({ type: 'tournament', t: await T.load(String(msg.id)) });
        break;
      case 'start_tournament': {
        const t = await T.create(String(msg.sport), (msg.entrants ?? []).map(String));
        send({ type: 'tournament', t });
        this.run(t);
        break;
      }
      case 'delete_tournament': {
        const t = await T.load(String(msg.id));
        this.deleted.add(t.id);
        await T.remove(t.id);
        send({ type: 'tournament_deleted', id: t.id, sport: t.sport });
        break;
      }
    }
  }

  /** Play a tournament's remaining matches, telling the viewer as each finishes. Only one page
   * plays a tournament: the others leave it be. */
  private run(t: T.Stored) {
    navigator.locks.request(`tournament/${t.id}`, { ifAvailable: true }, async (lock) => {
      if (!lock) return;
      const gone = async () => {
        await tick();
        return this.deleted.has(t.id);
      };
      try {
        for (let r = 0; r < t.rounds.length; r++) {
          for (const m of t.rounds[r]) {
            if (m.winner !== null) continue;
            m.status = 'playing';
            await T.save(t);
            this.send({ type: 'tournament', t });
            const ids = m.ab as string[];
            const res = await T.play(make(t.sport, ids, ids.map((i) => t.bots[i]), m.seed), t.sport, gone);
            if (res === null || this.deleted.has(t.id)) return;
            Object.assign(m, { winner: res.winner, score: res.score, end: res.end, status: 'done' });
            await T.save(t);
            this.send({ type: 'tournament', t });
          }
          T.advance(t, r);
        }
        await T.save(t);
        this.send({ type: 'tournament', t });
      } catch (e) {
        // a broken match stops the tournament where it is
        if (this.deleted.has(t.id)) return;
        console.error(e);
        Object.assign(t, { status: 'failed', error: `${(e as Error).name}: ${(e as Error).message}` });
        await T.save(t);
        this.send({ type: 'tournament', t });
      }
    });
  }
}
