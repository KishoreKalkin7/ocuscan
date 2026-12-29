import 'fake-indexeddb/auto';
import {
  _forgetMemory, clearScan, eyesReady, isDemoScan, loadEyes, loadForm, loadJob, loadResult,
  saveEye, saveForm, saveJob, saveResult,
} from './scanSession';

// The jsdom bundled with react-scripts has no structuredClone, which
// fake-indexeddb needs. Browsers clone File objects into IndexedDB natively;
// here a shallow stand-in is enough to test that data is read back from it.
if (typeof global.structuredClone === 'undefined') {
  global.structuredClone = cloneKeepingBlobs;
}
function cloneKeepingBlobs(v) {
  if (v instanceof Blob || v === null || typeof v !== 'object') return v;
  if (Array.isArray(v)) return v.map(cloneKeepingBlobs);
  return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, cloneKeepingBlobs(x)]));
}

const ok = { valid: true, reason: 'ok' };

beforeEach(() => clearScan());

test('the scan survives a page refresh (images, form, job and report)', async () => {
  const file = new File(['pixels'], 'left.png', { type: 'image/png' });
  await saveEye('left', { file, validation: ok, source: 'upload' });
  await saveForm({ age: '50' });
  await saveJob({ id: 'job-1' });
  await saveResult({ triage_summary: { badge: 'NORMAL' } });

  _forgetMemory(); // what a refresh does to in-page state

  const eyes = await loadEyes();
  expect(eyes.left.file.name).toBe('left.png');
  expect(eyes.left.validation.valid).toBe(true);
  expect((await loadForm()).age).toBe('50');
  expect((await loadJob()).id).toBe('job-1');
  expect((await loadResult()).triage_summary.badge).toBe('NORMAL');
});

test('choosing a new image discards the previous report', async () => {
  await saveResult({ x: 1 });
  await saveEye('right', { file: new File(['x'], 'r.png'), validation: ok, source: 'upload' });
  expect(await loadResult()).toBeUndefined();
});

test('eyes are only ready when both passed the quality check', () => {
  const f = new File(['x'], 'e.png');
  expect(eyesReady({})).toBe(false);
  expect(eyesReady({ left: { file: f, validation: ok }, right: { file: f, validation: { valid: false } } })).toBe(false);
  expect(eyesReady({ left: { file: f, validation: ok }, right: { file: f, validation: { valid: false, unchecked: true } } })).toBe(false);
  expect(eyesReady({ left: { file: f, validation: ok }, right: { file: f, validation: ok } })).toBe(true);
});

test('sample photos or a demo profile make the scan a demo', () => {
  expect(isDemoScan({ left: { source: 'upload' }, right: { source: 'upload' } }, {})).toBe(false);
  expect(isDemoScan({ left: { source: 'sample' }, right: { source: 'upload' } }, {})).toBe(true);
  expect(isDemoScan({ left: { source: 'upload' }, right: { source: 'upload' } }, { preset: true })).toBe(true);
});

test('two eyes saved at the same moment are both kept', async () => {
  const f = (n) => new File(['x'], n, { type: 'image/png' });
  await Promise.all([
    saveEye('left', { file: f('l.png'), validation: ok, source: 'upload' }),
    saveEye('right', { file: f('r.png'), validation: ok, source: 'upload' }),
  ]);
  _forgetMemory();
  const eyes = await loadEyes();
  expect(eyes.left.file.name).toBe('l.png');
  expect(eyes.right.file.name).toBe('r.png');
});
