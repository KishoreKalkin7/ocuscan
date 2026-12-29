/**
 * The scan in progress: both eye images (with their quality-check result),
 * the patient form, the running analysis job and the finished report.
 *
 * This used to live in window.* globals, so a page refresh lost everything
 * (or, worse, the Analysing page silently ran the sample images). It is now
 * kept in IndexedDB, which can store the image files themselves and survives
 * a refresh. If IndexedDB is unavailable (private browsing in some
 * browsers, tests) it falls back to memory for the current page.
 */

const DB_NAME = 'ocuscan-session';
const STORE = 'kv';
const memory = new Map();
let dbPromise = null;

function openDb() {
  if (typeof indexedDB === 'undefined' || !indexedDB) return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(STORE);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch (e) {
      resolve(null);
    }
  });
}

function db() {
  if (!dbPromise) dbPromise = openDb();
  return dbPromise;
}

function tx(mode, fn) {
  return db().then((d) => {
    if (!d) return undefined;
    return new Promise((resolve) => {
      try {
        const t = d.transaction(STORE, mode);
        const result = fn(t.objectStore(STORE));
        t.oncomplete = () => resolve(result && 'result' in result ? result.result : undefined);
        t.onerror = () => resolve(undefined);
        t.onabort = () => resolve(undefined);
      } catch (e) {
        resolve(undefined);
      }
    });
  });
}

async function put(key, value) {
  memory.set(key, value);
  await tx('readwrite', (s) => s.put(value, key));
}

async function get(key) {
  if (memory.has(key)) return memory.get(key);
  const value = await tx('readonly', (s) => s.get(key));
  if (value !== undefined) memory.set(key, value);
  return value;
}

async function remove(key) {
  memory.delete(key);
  await tx('readwrite', (s) => s.delete(key));
}

// ---- eyes -----------------------------------------------------------------
// Each eye: { file: File, validation: {valid, reason, ...}, source: 'upload' | 'sample' }

// Saves run one after another: two eyes chosen at the same moment must not
// both read the old record and overwrite each other's photo.
let writeQueue = Promise.resolve();
function serial(fn) {
  const run = writeQueue.then(fn, fn);
  writeQueue = run.catch(() => {});
  return run;
}

export function saveEye(side, entry) {
  return serial(async () => {
    const eyes = { ...((await get('eyes')) || {}) };
    eyes[side] = entry;
    await put('eyes', eyes);
    // New images mean any earlier job or report no longer belongs to this scan.
    await remove('job');
    await remove('result');
  });
}

export async function loadEyes() {
  return (await get('eyes')) || {};
}

/** Both eyes present and both passed the server's quality check. */
export function eyesReady(eyes) {
  return Boolean(eyes?.left?.file && eyes?.right?.file && eyes.left.validation?.valid && eyes.right.validation?.valid);
}

// ---- patient form ---------------------------------------------------------
export async function saveForm(form) {
  await put('form', form);
  await remove('job');
  await remove('result');
}

export async function loadForm() {
  return get('form');
}

/** A scan is a demo if it uses a bundled sample photo or a preset patient profile. */
export function isDemoScan(eyes, form) {
  return Boolean(eyes?.left?.source === 'sample' || eyes?.right?.source === 'sample' || form?.preset);
}

// ---- running analysis -----------------------------------------------------
export async function saveJob(job) {
  await put('job', job);
}

export async function loadJob() {
  return get('job');
}

export async function clearJob() {
  await remove('job');
}

// ---- finished report ------------------------------------------------------
export async function saveResult(result) {
  await put('result', result);
}

export async function loadResult() {
  return get('result');
}

/** Forget the whole scan (after "New patient scan"). */
export function clearScan() {
  return serial(() => Promise.all(['eyes', 'form', 'job', 'result'].map(remove)));
}

/** For tests: drop the in-memory copy (simulates a page refresh). */
export function _forgetMemory() {
  memory.clear();
}
