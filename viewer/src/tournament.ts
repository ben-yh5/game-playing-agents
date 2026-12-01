// Tournaments: 16 bots (any of yours, the rest random), seeded by rating, four knockout rounds of
// short matches. The server plays them much faster than real time; every match can be watched.
import { botLine } from './bots';
import { esc, Page, prettySport } from './pages';
import type { Tournament } from './types';

const when = (t: number) => new Date(t * 1000).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });

export class TournamentPage extends Page {
  private chosen = new Map<string, string>();     // per sport: the tournament on show
  private picking: Set<string> | null = null;     // the new-tournament form: your bots picked

  /** show this tournament (one just started) */
  select(sport: string, id: string) {
    this.chosen.set(sport, id);
    this.refresh();
  }

  protected render() {
    const list = this.store.tournaments(this.sport);
    const id = this.chosen.get(this.sport) ?? list[0]?.id;
    const t = id ? this.store.tournament(id) : undefined;
    this.root.innerHTML = `<div class="pg-head"><h2>${prettySport(this.sport)} tournaments</h2>
        <button id="tNew" class="primary">New tournament</button></div>
      <div class="muted lab-intro">16 bots, seeded by rating, play knockout rounds of short matches. Enter your own bots;
        the rest of the field is random bots of about every level. Click a finished match to watch it.</div>`;
    this.root.querySelector<HTMLButtonElement>('#tNew')!.onclick = () => {
      this.picking = new Set();
      this.refresh();
    };
    if (this.picking) this.root.appendChild(this.form());
    if (!list.length && !this.picking) {
      this.root.insertAdjacentHTML('beforeend', '<div class="empty">No tournaments yet. Start one with <b>New tournament</b>.</div>');
      return;
    }
    if (list.length > 1) {
      const chips = document.createElement('div');
      chips.className = 'seg chips t-list';
      chips.innerHTML = list.slice(0, 12).map((x) => `<button data-t="${x.id}" class="${x.id === id ? 'on' : ''}">${when(x.created)}${
        x.status === 'playing' ? ' · playing' : x.champion ? ` · ${esc(x.champion)}` : x.status === 'failed' ? ' · failed' : ''}</button>`).join('');
      for (const b of chips.querySelectorAll<HTMLButtonElement>('[data-t]')) b.onclick = () => this.select(this.sport, b.dataset.t!);
      this.root.appendChild(chips);
    }
    if (t) this.root.appendChild(this.bracket(t));
    else if (id) this.root.insertAdjacentHTML('beforeend', '<div class="empty">loading…</div>');
  }

  private form() {
    const f = document.createElement('div');
    f.className = 'card lab-form';
    const mine = this.store.botsFor(this.sport);
    const pick = this.picking!;
    f.innerHTML = `<div class="lab-top"><b>New ${prettySport(this.sport).toLowerCase()} tournament</b><span class="grow"></span><button id="tfCancel">Cancel</button></div>
      ${mine.length ? `<div class="muted">Enter your bots (up to 16); random bots fill the rest of the field.</div>
        <div class="t-pick">${mine.map((b) => `<label><input type="checkbox" data-id="${b.id}" ${pick.has(b.id!) ? 'checked' : ''}/> <b>${esc(b.name)}</b> <span class="muted small">${botLine(b)}</span></label>`).join('')}</div>`
        : `<div class="muted">All 16 will be random bots. Make your own under <a href="#/${this.sport}/bots">Your bots</a> to enter them.</div>`}
      <div class="lab-top"><span class="grow"></span><button id="tfGo" class="primary">Start with ${pick.size ? `${pick.size} of yours and ${16 - pick.size} random` : '16 random bots'}</button></div>`;
    for (const c of f.querySelectorAll<HTMLInputElement>('input[type=checkbox]'))
      c.onchange = () => {
        if (c.checked && pick.size < 16) pick.add(c.dataset.id!);
        else pick.delete(c.dataset.id!);
        this.refresh();
      };
    f.querySelector<HTMLButtonElement>('#tfCancel')!.onclick = () => {
      this.picking = null;
      this.refresh();
    };
    f.querySelector<HTMLButtonElement>('#tfGo')!.onclick = () => {
      this.store.send({ type: 'start_tournament', sport: this.sport, entrants: [...pick] });
      this.picking = null;
      this.chosen.delete(this.sport);           // show the new one when it arrives (newest first)
      this.refresh();
    };
    return f;
  }

  private bracket(t: Tournament) {
    const el = document.createElement('div');
    const by = new Map(t.entrants.map((e) => [e.id, e]));
    const champ = t.rounds[t.rounds.length - 1][0];
    const winner = champ.winner === null ? null : by.get(champ.ab[champ.winner]!);
    const status = t.status === 'failed' ? `stopped: ${esc(t.error ?? 'a match failed')}` : t.status === 'done'
      ? `Champion: <b>${esc(winner?.name ?? '')}</b>` : 'playing…';
    const side = (m: Tournament['rounds'][0][0], i: number) => {
      const e = m.ab[i] ? by.get(m.ab[i]!) : null;
      const won = m.winner === i;
      return `<div class="t-side ${won ? 'won' : m.winner !== null ? 'lost' : ''}"><span class="t-seed">${e ? e.seed : ''}</span>
        <span class="t-name">${e ? esc(e.name) : '<span class="muted">—</span>'}</span><span class="t-score">${m.score ? m.score[i] : ''}</span></div>`;
    };
    el.innerHTML = `<div class="t-status muted">${when(t.created)} · ${status} · <button class="danger" id="tDel">Delete</button></div>
      <div class="t-bracket">${t.rounds.map((ms, r) => `<div class="t-round"><div class="t-rname">${t.round_names[r]}</div>${ms.map((m, j) => `
        <button class="t-match ${m.status}" data-r="${r}" data-j="${j}" ${m.status === 'done' ? '' : 'disabled'}
          title="${m.status === 'done' ? 'watch this match' : m.status}">${side(m, 0)}${side(m, 1)}${m.status === 'playing' ? '<i class="t-live">playing</i>' : ''}</button>`).join('')}</div>`).join('')}</div>
      <details class="t-entrants"><summary class="muted">The field: seeds and ratings</summary><table class="standings">
        <tr><th>Seed</th><th>Bot</th><th>Rating</th><th></th></tr>
        ${t.entrants.map((e) => `<tr><td>${e.seed}</td><td>${esc(e.name)}</td><td>${e.rating ?? '—'}</td><td><button data-edit="${e.id}">Open in editor</button></td></tr>`).join('')}
      </table></details>`;
    for (const b of el.querySelectorAll<HTMLButtonElement>('.t-match.done'))
      b.onclick = () => this.watch(t.sport, { replay: { id: t.id, round: Number(b.dataset.r), match: Number(b.dataset.j) } });
    el.querySelector<HTMLButtonElement>('#tDel')!.onclick = () => {
      if (!confirm(`Delete this tournament${t.status === 'playing' ? ' (it stops playing)' : ''} and its replays?`)) return;
      this.store.send({ type: 'delete_tournament', id: t.id });
      this.chosen.delete(t.sport);
    };
    for (const b of el.querySelectorAll<HTMLButtonElement>('[data-edit]'))
      b.onclick = () => this.store.send({ type: 'bot', id: b.dataset.edit, sport: t.sport, fresh: true });
    return el;
  }
}
