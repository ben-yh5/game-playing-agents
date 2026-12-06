// Plays a short match of every sport through the in-browser server's sessions: each must finish, the
// same seed must play the same match again (tournament replays depend on it), and it reports how much
// faster than real time the sim runs here.
// Run (in viewer/): npm run check:matches
import { random_bot } from '../src/local/bots';
import { Session, type Advancing } from '../src/local/session';
import { TeamSession } from '../src/local/team_session';
import { is_team, SPORT_NAMES } from '../src/local/bots';
import { play } from '../src/local/tournament';

// a random bot against the baseline bot (two evolved random bots can rally a long time in tennis)
const make = (sport: string, seed: number): Advancing =>
  new (is_team(sport) ? TeamSession : Session)(sport, [`rand/${sport}/${seed}`, 'scripted'], [random_bot(sport, seed), null], seed);
const now = () => performance.now() / 1000;
const never = async () => false;

let failed = false;
for (const sport of process.argv.slice(2).length ? process.argv.slice(2) : SPORT_NAMES) {
  const t0 = now();
  const a = await play(make(sport, 7), sport, never);
  const secs = now() - t0;
  const b = await play(make(sport, 7), sport, never);
  const same = JSON.stringify(a) === JSON.stringify(b);
  if (!a || !same) failed = true;
  console.log(`${sport}: ${a?.score.join('-')} after ${a?.end.toFixed(0)} s of play, ${(a!.end / secs).toFixed(0)}x real time${same ? '' : ' — FAIL: the same seed played a different match'}`);
}
process.exit(failed ? 1 : 0);
