// How a team sport plays, over six 2-minute games between random bots: what kinds of contact happen
// and how fast, how points end, how long rallies are, and (soccer) how far kicks taken on the run
// turn from the run.
// Run (in viewer/): npm run stats:play -- soccer_3v3   (or volleyball, basketball)
import { random_bot } from '../src/local/bots';
import { TeamSession } from '../src/local/team_session';
const sport = process.argv[2];
const seeds = [1,2,3,4,5,6];
const kinds: Record<string, number> = {}; const angs: number[] = []; const speeds: Record<string, number[]> = {};
const reasons: Record<string, number> = {};
let points = 0, touches = 0, frames = 0; const rally: number[] = []; let cur = 0;
for (const seed of seeds) {
  const s = new TeamSession(sport, ['a','b'], [random_bot(sport, seed), random_bot(sport, seed+100)], seed);
  let last: any = null;
  for (let it = 0; it < 120; it++) {
    const [fr, ev] = s.advance(60); frames += fr.length;
    for (const e of ev as any[]) {
      if (e.type === 'hit') {
        kinds[e.kind] = (kinds[e.kind] ?? 0) + 1; touches++; cur++;
        (speeds[e.kind] ??= []).push(e.speed);
        // player velocity at the nearest frame before
        const f = fr.filter((x: any) => x.t <= e.t).pop() ?? last;
        if (f && sport === 'soccer_3v3' && ['pass','shot','chip','clearance'].includes(e.kind)) {
          const p = f.p[e.player]; const vs = Math.hypot(p[3], p[4]);
          // ball velocity after: next frame
          const g = fr.find((x: any) => x.t > e.t + 0.03);
          if (g && vs > 1.5) { const bv = g.bv; const a = Math.atan2(bv[1], bv[0]) - Math.atan2(p[4], p[3]); angs.push(Math.abs(Math.atan2(Math.sin(a), Math.cos(a))) * 180 / Math.PI); }
        }
      }
      if (e.type === 'point') { reasons[e.reason] = (reasons[e.reason] ?? 0) + 1; points++; rally.push(cur); cur = 0; }
    }
    last = fr[fr.length - 1];
  }
}
console.log('kinds', kinds);
console.log('point reasons', reasons);
for (const k in speeds) { const v = speeds[k].sort((a,b)=>a-b); console.log(k, 'median speed', v[v.length>>1].toFixed(1)); }
console.log('points', points, 'mins', (frames/60/60).toFixed(1), 'touches/point', (touches/points).toFixed(1));
const rs = rally.sort((a,b)=>a-b); console.log('rally touches p25/50/75', rs[rs.length>>2], rs[rs.length>>1], rs[(3*rs.length)>>2]);
if (angs.length) { const b = [0,0,0,0]; for (const a of angs) b[Math.min(3, Math.floor(a/45))]++; console.log('kick vs run angle (running>1.5m/s):', angs.length, 'kicks; 0-45/45-90/90-135/135-180:', b.map(x=>(100*x/angs.length).toFixed(0)+'%').join(' ')); }
