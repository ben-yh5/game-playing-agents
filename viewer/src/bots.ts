// Your bots: make bots (a racket player, or a team of players), edit any bot as a copy of your
// own, and send them against a random bot or each other. A racket bot plays every racket sport.
import { esc, kindOf, Page, prettySport, styleBars, styleWords, trait, words } from './pages';
import type { Body, Bot, Person } from './types';

/** body sliders: [key, label, min, max, step, shown as] (ranges as the server checks them) */
type Show = (v: number, b: Body) => string;
const BODY: [keyof Body, string, number, number, number, Show][] = [
  ['height', 'Height', 1.4, 2.2, 0.01, (v) => `${Math.round(v * 100)} cm`],
  ['span', 'Arm span', 0.9, 1.1, 0.005, (v, b) => `${Math.round(v * b.height * 100)} cm`],
  ['agility', 'Agility', 0.8, 1.2, 0.01, (v) => `${v >= 1 ? '+' : '−'}${Math.round(Math.abs(v - 1) * 100)}% speed`],
  ['reaction', 'Reaction', 0.13, 0.3, 0.005, (v) => `${Math.round(v * 1000)} ms`],
  ['misread', 'Reads the ball', 0.25, 0.8, 0.01, (v) => (v < 0.4 ? 'early' : v < 0.6 ? 'fairly well' : 'late')],
  ['fatigue', 'Stamina', 0.05, 0.5, 0.01, (v) => `${Math.round(v * 100)}% slower when tired`],
];

const people = (b: Bot): Person[] => b.players ?? [b as unknown as Person];
const personLine = (p: Person) =>
  `${p.age} · ${Math.round(p.body.height * 100)} cm · ${p.body.hand < 0 ? 'lefty' : 'righty'} · agility ${p.body.agility.toFixed(2)}`;

export function botLine(b: Bot) {
  return b.players ? b.players.map((p) => esc(p.name.split(' ')[0])).join(', ') : personLine(b as unknown as Person);
}

export class BotsPage extends Page {
  private draft: Bot | null = null;          // what the form edits (arm spans as a share of height)
  private from = '';                         // the bot it was copied from, if any
  private form: HTMLElement | null = null;

  /** edit a bot: one of yours, or a copy of any other */
  open(bot: Bot) {
    const d: Bot = structuredClone(bot);
    this.from = d.id && !d.id.startsWith('custom/') ? d.name : '';
    if (this.from) delete d.id;
    for (const p of people(d)) p.body.span /= p.body.height;
    this.draft = d;
    this.form = null;
    this.refresh();
  }

  protected render() {
    if (this.form && this.root.contains(this.form)) return;      // keep an open form as typed
    const team = kindOf(this.sport) !== 'racket';
    this.root.innerHTML = `<div class="pg-head"><h2>Your ${team ? `${prettySport(this.sport).toLowerCase()} teams` : 'bots'}</h2>
        <button id="bNew" class="primary">New ${team ? 'team' : 'bot'}</button></div>
      <div class="muted lab-intro">${team ? `A team is ${this.sport === 'volleyball' ? 'two' : 'three'} players with their own bodies, and a way of playing.`
        : 'A bot is a player: who they are, their body and how they like to play. Racket bots play badminton, tennis and table tennis.'}
        Start from a random one, or open any bot from a match or a tournament and save a copy.</div>`;
    this.root.querySelector<HTMLButtonElement>('#bNew')!.onclick = () => this.random();
    if (this.draft) {
      this.form = document.createElement('div');
      this.form.className = 'card cr-form';
      this.root.appendChild(this.form);
      this.drawForm();
    }
    const mine = this.store.botsFor(this.sport);
    if (!mine.length) {
      this.root.insertAdjacentHTML('beforeend', `<div class="empty">None yet. Make one with <b>New ${team ? 'team' : 'bot'}</b>.</div>`);
      return;
    }
    const grid = document.createElement('div');
    grid.className = 'pl-grid';
    grid.innerHTML = mine.map((b) => `<div class="card cr-card" data-id="${b.id}">
        <div class="card-top"><b>${esc(b.name)}</b></div>
        <div class="muted small">${botLine(b)}</div>
        <div class="muted">${styleWords(b.style)}</div>
        ${styleBars(b.style)}
        <div class="cr-play"><select><option value="">vs a random bot</option>${mine.filter((o) => o.id !== b.id)
          .map((o) => `<option value="${o.id}">vs ${esc(o.name)}</option>`).join('')}</select>
          <button class="primary" data-a="play">Play</button></div>
        <div class="cr-actions"><button data-a="edit">Edit</button><button data-a="delete" class="danger">Delete</button></div>
      </div>`).join('');
    for (const c of grid.querySelectorAll<HTMLElement>('.cr-card')) {
      const b = mine.find((x) => x.id === c.dataset.id)!;
      c.querySelector<HTMLButtonElement>('[data-a=play]')!.onclick = () => {
        const o = c.querySelector('select')!.value || `rand/${this.sport}/${1 + Math.floor(Math.random() * 1e9)}`;
        this.watch(this.sport, { ids: [b.id!, o] });
      };
      c.querySelector<HTMLButtonElement>('[data-a=edit]')!.onclick = () => this.open(b);
      c.querySelector<HTMLButtonElement>('[data-a=delete]')!.onclick = () => {
        if (confirm(`Delete ${b.name}? This can't be undone.`)) this.store.send({ type: 'delete_bot', id: b.id });
      };
    }
    this.root.appendChild(grid);
  }

  /** a random bot from the server, to start from */
  private random() {
    this.store.send({ type: 'bot', id: `rand/${this.sport}/${1 + Math.floor(Math.random() * 1e9)}`, sport: this.sport, fresh: true });
  }

  private drawForm() {
    const f = this.form!;
    const d = this.draft!;
    const slider = (k: string, label: string, min: number, max: number, step: number, v: number, shown: string, who: number) =>
      `<label class="cr-row"><span>${label}</span><input type="range" data-p="${who}" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${v}" /><output>${shown}</output></label>`;
    const person = (p: Person, j: number, named: boolean) => `<div class="cr-person">
        ${named ? `<label class="cr-row"><span>Name</span><input data-name="${j}" maxlength="24" value="${esc(p.name)}" /></label>` : ''}
        <label class="cr-row"><span>Age</span><input data-age="${j}" type="number" min="12" max="80" value="${p.age}" /></label>
        <div class="cr-row"><span>Hand</span><div class="seg chips"><button data-h="${j}:1" class="${p.body.hand > 0 ? 'on' : ''}">right</button><button data-h="${j}:-1" class="${p.body.hand < 0 ? 'on' : ''}">left</button></div></div>
        ${BODY.map(([k, label, min, max, step, show]) => slider(k, label, min, max, step, p.body[k], show(p.body[k], p.body), j)).join('')}
      </div>`;
    const team = !!d.players;
    f.innerHTML = `<div class="lab-top"><b>${this.from ? `A copy of ${esc(this.from)}` : d.id ? `Edit ${esc(d.name)}` : `New ${team ? 'team' : 'bot'}`}</b><span class="grow"></span>
        <button id="crRoll">Random</button><button id="crCancel">Cancel</button></div>
      <div class="cr-cols"><div>
        <label class="cr-row"><span>${team ? 'Team' : 'Name'}</span><input id="crName" maxlength="24" value="${esc(d.name)}" /></label>
        ${team ? d.players!.map((p, j) => `<details class="cr-player" ${j === 0 ? 'open' : ''}><summary>${esc(p.name)}</summary>${person(p, j, true)}</details>`).join('')
          : person(d as unknown as Person, 0, false)}
      </div><div>
        <div class="muted small">How ${team ? 'the team plays' : 'they play'}</div>
        ${Object.keys(d.style).map((k) => {
          const [lo, hi] = words(k);
          return `<label class="cr-row cr-style"><span>${trait(k)}</span><small>${lo}</small><input type="range" data-s="${k}" min="0" max="1" step="0.01" value="${d.style[k]}" /><small>${hi}</small></label>`;
        }).join('')}
        <div class="hint">the middle of each is the baseline bot</div>
      </div></div>
      <div class="lab-top"><span class="grow"></span><button id="crSave" class="primary">${d.id ? 'Save' : 'Save as yours'}</button></div>`;
    const who = (j: number) => people(d)[j];
    for (const i of f.querySelectorAll<HTMLInputElement>('input[type=range]'))
      i.oninput = () => {
        if (i.dataset.s) return void (d.style[i.dataset.s] = Number(i.value));
        const p = who(Number(i.dataset.p));
        const k = i.dataset.k as keyof Body;
        p.body[k] = Number(i.value);
        for (const o of f.querySelectorAll<HTMLInputElement>(`input[data-p="${i.dataset.p}"]`)) {
          const row = BODY.find((x) => x[0] === o.dataset.k)!;
          o.nextElementSibling!.textContent = row[5](p.body[row[0]], p.body);
        }
      };
    for (const b of f.querySelectorAll<HTMLButtonElement>('[data-h]'))
      b.onclick = () => {
        const [j, h] = b.dataset.h!.split(':').map(Number);
        who(j).body.hand = h;
        for (const x of f.querySelectorAll<HTMLButtonElement>(`[data-h^="${j}:"]`)) x.classList.toggle('on', x === b);
      };
    f.querySelector<HTMLButtonElement>('#crRoll')!.onclick = () => this.random();
    f.querySelector<HTMLButtonElement>('#crCancel')!.onclick = () => this.close();
    f.querySelector<HTMLButtonElement>('#crSave')!.onclick = () => {
      this.keepTyped();
      const bot = structuredClone(d);
      for (const p of people(bot)) p.body.span *= p.body.height;
      this.store.send({ type: 'save_bot', bot });
      this.close();
    };
  }

  private keepTyped() {
    const f = this.form!;
    const d = this.draft!;
    d.name = f.querySelector<HTMLInputElement>('#crName')!.value;
    for (const i of f.querySelectorAll<HTMLInputElement>('[data-age]')) people(d)[Number(i.dataset.age)].age = Number(i.value);
    for (const i of f.querySelectorAll<HTMLInputElement>('[data-name]')) people(d)[Number(i.dataset.name)].name = i.value;
  }

  private close() {
    this.form = null;
    this.draft = null;
    this.refresh();
  }
}
