// Create: make your own players (a name, an age, a body and a playing style) and send them
// against the bot, a tournament's best or each other. They play every racket sport.
import { esc, Page, playerId, prettySport, styleBars, styleWords, WORDS } from './pages';
import type { CustomPlayer } from './types';

const STYLE = ['aggression', 'power', 'margin', 'touch', 'width', 'position'];
export const RACKET = ['badminton', 'tennis', 'pickleball', 'table_tennis'];

/** body sliders: [key, label, min, max, step, shown as] (ranges as the server checks them) */
const BODY: [string, string, number, number, number, (v: number, p: Draft) => string][] = [
  ['height', 'Height', 1.4, 2.2, 0.01, (v) => `${Math.round(v * 100)} cm`],
  ['span', 'Arm span', 0.9, 1.1, 0.005, (v, p) => `${Math.round(v * p.body.height * 100)} cm`],
  ['reaction', 'Reaction', 0.13, 0.3, 0.005, (v) => `${Math.round(v * 1000)} ms`],
  ['misread', 'Reads the ball', 0.25, 0.8, 0.01, (v) => (v < 0.4 ? 'early' : v < 0.6 ? 'fairly well' : 'late')],
  ['fatigue', 'Tires', 0.05, 0.5, 0.01, (v) => `${Math.round(v * 100)}% slower when tired`],
];

/** the form edits arm span as a share of height */
type Draft = Omit<CustomPlayer, 'id'> & { id?: string };

const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** a random adult, drawn as traits.py draws tournament players */
function randomDraft(): Draft {
  const man = Math.random() < 0.5;
  const height = clamp(man ? 1.753 + 0.075 * gauss() : 1.618 + 0.071 * gauss(), 1.4, 2.2);
  return {
    name: '', age: Math.round(clamp(27 + 6 * gauss(), 16, 45)),
    body: {
      height, span: height * clamp(1 + 0.025 * gauss(), 0.9, 1.1), hand: Math.random() < 0.106 ? -1 : 1,
      reaction: clamp(0.2 + 0.025 * gauss(), 0.13, 0.3), misread: clamp(0.5 + 0.08 * gauss(), 0.25, 0.8),
      fatigue: clamp(0.25 + 0.08 * gauss(), 0.05, 0.5),
    },
    style: Object.fromEntries(STYLE.map((k) => [k, 0.5])),
  };
}

const bodyText = (p: CustomPlayer) =>
  `${p.age} · ${Math.round(p.body.height * 100)} cm · ${p.body.hand < 0 ? 'left' : 'right'}-handed · reacts ${Math.round(p.body.reaction * 1000)} ms`;

export class CreatePage extends Page {
  private draft: Draft | null = null;
  private form: HTMLElement | null = null;

  protected render() {
    if (this.form && this.root.contains(this.form)) return;      // keep an open form as typed
    const racket = RACKET.includes(this.sport);
    this.root.innerHTML = `<div class="pg-head"><h2>Your players</h2><button id="crNew" class="primary">New player</button></div>
      <div class="muted lab-intro">Make a player: who they are, their body and how they like to play. They play
        every racket sport, against the baseline bot, a tournament's best or each other.</div>`;
    this.root.querySelector<HTMLButtonElement>('#crNew')!.onclick = () => this.open(randomDraft());
    if (!racket) {
      this.root.insertAdjacentHTML('beforeend', `<div class="empty">Your players play the racket sports: ${RACKET.map(prettySport).join(', ')}.</div>`);
      return;
    }
    const ps = this.store.custom;
    if (!ps.length) {
      this.root.insertAdjacentHTML('beforeend', '<div class="empty">No players yet. Make one with <b>New player</b>.</div>');
      return;
    }
    const grid = document.createElement('div');
    grid.className = 'pl-grid';
    grid.innerHTML = ps.map((p) => `<div class="card cr-card" data-id="${p.id}">
        <div class="card-top"><b>${esc(p.name)}</b></div>
        <div class="muted small">${bodyText(p)}</div>
        <div class="muted">${styleWords(STYLE, STYLE.map((k) => p.style[k]))}</div>
        ${styleBars(STYLE, STYLE.map((k) => p.style[k]))}
        <div class="cr-play"><select>${this.opponents(p).map((o, i) => `<option value="${i}">${esc(o.label)}</option>`).join('')}</select>
          <button class="primary" data-a="play">Play</button></div>
        <div class="cr-actions"><button data-a="edit">Edit</button><button data-a="delete" class="danger">Delete</button></div>
      </div>`).join('');
    for (const c of grid.querySelectorAll<HTMLElement>('.cr-card')) {
      const p = ps.find((x) => x.id === c.dataset.id)!;
      c.querySelector<HTMLButtonElement>('[data-a=play]')!.onclick = () => {
        const o = this.opponents(p)[Number(c.querySelector('select')!.value)];
        this.watch(this.sport, [`custom/${p.id}`, o.id], `${p.name} vs ${o.label}`);
      };
      c.querySelector<HTMLButtonElement>('[data-a=edit]')!.onclick = () => this.open(structuredClone(p));
      c.querySelector<HTMLButtonElement>('[data-a=delete]')!.onclick = () => {
        if (confirm(`Delete ${p.name}? This can't be undone.`)) this.store.send({ type: 'delete_player', id: p.id });
      };
    }
    this.root.appendChild(grid);
  }

  /** who a player can play here: the bot, this sport's current top players, and your others */
  private opponents(me: CustomPlayer) {
    const out = [{ id: 'scripted', label: 'the baseline bot' }];
    const r = this.store.current(this.sport);
    for (const p of r?.standings?.players.slice(0, 5) ?? [])
      out.push({ id: playerId(r!.name, r!.standings!.season, p), label: `${p.name} (#${p.rank} of ${r!.name})` });
    for (const p of this.store.custom) if (p.id !== me.id) out.push({ id: `custom/${p.id}`, label: p.name });
    return out;
  }

  private open(p: Draft) {
    // the form edits arm span as a share of height
    const d: Draft = structuredClone(p);
    d.body.span = d.body.span / d.body.height;
    this.draft = d;
    this.refresh();
    const f = document.createElement('div');
    f.className = 'card cr-form';
    this.form = f;
    this.root.insertBefore(f, this.root.children[2] ?? null);
    this.drawForm();
  }

  private drawForm() {
    const f = this.form!;
    const d = this.draft!;
    const row = (k: string, label: string, min: number, max: number, step: number, v: number, shown: string, src: string) =>
      `<label class="cr-row"><span>${label}</span><input type="range" data-src="${src}" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${v}" /><output>${shown}</output></label>`;
    f.innerHTML = `<div class="lab-top"><b>${d.id ? `Edit ${esc(d.name)}` : 'New player'}</b><span class="grow"></span>
        <button id="crRoll">Random body</button><button id="crCancel">Cancel</button></div>
      <div class="cr-cols"><div>
        <label class="cr-row"><span>Name</span><input id="crName" maxlength="24" value="${esc(d.name)}" placeholder="their name" /></label>
        <label class="cr-row"><span>Age</span><input id="crAge" type="number" min="12" max="80" value="${d.age}" /></label>
        <div class="cr-row"><span>Hand</span><div class="seg chips"><button data-h="1" class="${d.body.hand > 0 ? 'on' : ''}">right</button><button data-h="-1" class="${d.body.hand < 0 ? 'on' : ''}">left</button></div></div>
        ${BODY.map(([k, label, min, max, step, show]) => row(k, label, min, max, step, (d.body as any)[k], show((d.body as any)[k], d), 'body')).join('')}
      </div><div>
        ${STYLE.map((k) => {
          const [lo, hi] = WORDS[k];
          return `<label class="cr-row cr-style"><span>${k}</span><small>${lo}</small><input type="range" data-src="style" data-k="${k}" min="0" max="1" step="0.01" value="${d.style[k]}" /><small>${hi}</small></label>`;
        }).join('')}
        <div class="hint">the middle of each is the baseline bot</div>
      </div></div>
      <div class="lab-top"><span class="grow"></span><button id="crSave" class="primary">${d.id ? 'Save' : 'Create player'}</button></div>`;
    for (const i of f.querySelectorAll<HTMLInputElement>('input[type=range]'))
      i.oninput = () => {
        const src = i.dataset.src === 'body' ? (d.body as any) : d.style;
        src[i.dataset.k!] = Number(i.value);
        const b = BODY.find((x) => x[0] === i.dataset.k);
        if (b) i.nextElementSibling!.textContent = b[5](Number(i.value), d);
        if (i.dataset.k === 'height') {             // arm span is shown in cm
          const s = f.querySelector<HTMLInputElement>('input[data-k=span]')!;
          s.nextElementSibling!.textContent = BODY[1][5](d.body.span, d);
        }
      };
    for (const b of f.querySelectorAll<HTMLButtonElement>('[data-h]'))
      b.onclick = () => {
        d.body.hand = Number(b.dataset.h);
        for (const x of f.querySelectorAll('[data-h]')) x.classList.toggle('on', x === b);
      };
    f.querySelector<HTMLButtonElement>('#crRoll')!.onclick = () => {
      const r = randomDraft();
      d.body = { ...r.body, span: r.body.span / r.body.height };
      d.age = r.age;
      this.keepNames();
      this.drawForm();
    };
    f.querySelector<HTMLButtonElement>('#crCancel')!.onclick = () => this.close();
    f.querySelector<HTMLButtonElement>('#crSave')!.onclick = () => {
      this.keepNames();
      if (!d.name.trim()) return void f.querySelector<HTMLInputElement>('#crName')!.focus();
      const player = { ...d, body: { ...d.body, span: d.body.span * d.body.height } };
      this.store.send({ type: 'save_player', player });
      this.close();
    };
  }

  private keepNames() {
    const f = this.form!;
    this.draft!.name = f.querySelector<HTMLInputElement>('#crName')!.value;
    this.draft!.age = Number(f.querySelector<HTMLInputElement>('#crAge')!.value);
  }

  private close() {
    this.form = null;
    this.draft = null;
    this.refresh();
  }
}
