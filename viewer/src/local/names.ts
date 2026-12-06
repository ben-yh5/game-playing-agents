// Made-up names, derived from ids so they never change and need nothing stored: players are people
// ("Krairstou Benva"), and a team is a club ("Krairstou Comets") with a roster of people. A port of
// server/names.py (with this sim's own random numbers, so the names differ from the Python server's).
import { seeded } from '../sim/rng';

const ON = ['b', 'c', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'm', 'n', 'p', 'r', 's', 't', 'v', 'z', 'br', 'kr', 'st'];
const NU = ['a', 'e', 'i', 'o', 'u', 'ai', 'ei', 'ou'];
const CO = ['', 'n', 'r', 's', 'l', 'x', 'th'];

const MASCOTS = ['Comets', 'Herons', 'Foxes', 'Owls', 'Otters', 'Falcons', 'Tigers', 'Wolves', 'Bears', 'Hawks',
  'Ravens', 'Sharks', 'Rockets', 'Rams', 'Bisons', 'Pumas', 'Vipers', 'Hornets', 'Eagles', 'Cranes',
  'Badgers', 'Stags', 'Gulls', 'Orcas', 'Mustangs', 'Jaguars', 'Panthers', 'Lynxes', 'Coyotes', 'Kites',
  'Pelicans', 'Marlins', 'Wasps', 'Yaks', 'Geckos', 'Ibises', 'Moles', 'Beavers', 'Swifts', 'Bulls'];

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

export function player_name(pid: number) {
  const r = seeded(`name/${pid}`);
  const pick = (xs: string[]) => xs[Math.floor(r.uniform() * xs.length)];
  const syl = () => pick(ON) + pick(NU) + pick(CO);
  return `${cap(syl() + syl())} ${cap(syl() + pick(ON) + pick(NU))}`;
}

/** A made-up place name for a bloodline (two syllables of the founder's own name generator). */
const place = (root: number) => player_name(root + 104729).split(' ')[1];

export function team_name(team_id: number, root: number) {
  return `${place(root)} ${MASCOTS[Math.floor(seeded(`team/${team_id}`).uniform() * MASCOTS.length)]}`;
}

/** The team's n players' own names (seeded apart from racket players' names). */
export function roster(team_id: number, n: number) {
  return Array.from({ length: n }, (_, j) => player_name(1_000_003 + team_id * 8 + j));
}
