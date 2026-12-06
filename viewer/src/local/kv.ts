// A tiny key-value store on IndexedDB (a worker has no localStorage): bots and tournaments live here,
// in the visitor's own browser.
const DB = 'game-playing-agents';
const STORE = 'kv';

let db: Promise<IDBDatabase> | null = null;
function open() {
  db ??= new Promise((resolve, reject) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
  return db;
}

async function run<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const s = (await open()).transaction(STORE, mode).objectStore(STORE);
  return new Promise((resolve, reject) => {
    const r = f(s);
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}

export const get = <T>(key: string) => run<T | undefined>('readonly', (s) => s.get(key));
export const set = (key: string, value: unknown) => run('readwrite', (s) => s.put(value, key));
export const del = (key: string) => run('readwrite', (s) => s.delete(key));
/** every value whose key starts with prefix */
export const all = <T>(prefix: string) =>
  run<T[]>('readonly', (s) => s.getAll(IDBKeyRange.bound(prefix, prefix + '￿')));
