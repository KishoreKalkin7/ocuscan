import { render, screen, act } from '@testing-library/react';
import { MemoryRouter, Routes, Route } from 'react-router-dom';
import Analysing from './Analysing';
import { getAnalysisStatus, startAnalysis } from '../services/api';
import { clearScan, loadJob, loadResult, saveEye, saveForm, saveJob } from '../services/scanSession';

jest.mock('../services/api', () => ({
  startAnalysis: jest.fn(),
  getAnalysisStatus: jest.fn(),
  getHealth: jest.fn(() => Promise.resolve({})),
}));

const ok = { valid: true };
const steps = (statuses) => ['Image quality checks (both eyes)', 'Left eye: vessels, optic disc, lesions, measurements',
  'Right eye: vessels, optic disc, lesions, measurements', 'Risk-factor score and AI heatmaps',
  'Combining both eyes and saving the report'].map((label, i) => ({ label, status: statuses[i] || 'pending' }));

function renderAt() {
  return render(
    <MemoryRouter initialEntries={['/analysing']}>
      <Routes>
        <Route path="/analysing" element={<Analysing />} />
        <Route path="/capture" element={<div>CAPTURE PAGE</div>} />
        <Route path="/results" element={<div>RESULTS PAGE</div>} />
      </Routes>
    </MemoryRouter>
  );
}

async function tick(ms = 10) {
  await act(async () => { jest.advanceTimersByTime(ms); });
}

beforeEach(async () => {
  jest.useFakeTimers();
  startAnalysis.mockReset();
  getAnalysisStatus.mockReset();
  await clearScan();
  await saveEye('left', { file: new File(['x'], 'l.png', { type: 'image/png' }), validation: ok, source: 'upload' });
  await saveEye('right', { file: new File(['x'], 'r.png', { type: 'image/png' }), validation: ok, source: 'upload' });
  await saveForm({ age: 50, gender: 'male', smoking: 'never', alcohol: 'never', family_history: false, diabetes: false });
});

afterEach(() => jest.useRealTimers());

test('progress comes from the server, and a finished job opens the results', async () => {
  startAnalysis.mockResolvedValue({ job_id: 'j1' });
  getAnalysisStatus
    .mockResolvedValueOnce({ status: 'running', steps: steps(['done', 'running']), detail: 'Left eye: lesion detection', progress: 0.35 })
    .mockResolvedValueOnce({ status: 'done', steps: steps(['done', 'done', 'done', 'done', 'done']), progress: 1, result: { triage_summary: { badge: 'NORMAL' } } });
  renderAt();
  await tick();
  expect(await screen.findByText('Left eye: lesion detection')).toBeInTheDocument();
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '35');
  await tick(700);
  expect(await screen.findByText('RESULTS PAGE')).toBeInTheDocument();
  expect((await loadResult()).triage_summary.badge).toBe('NORMAL');
  expect(await loadJob()).toBeUndefined();
  expect(startAnalysis).toHaveBeenCalledTimes(1);
  expect(startAnalysis.mock.calls[0][0].get('is_demo')).toBe('false');
});

test('a rejected image shows the server reason and never produces a result', async () => {
  startAnalysis.mockResolvedValue({ job_id: 'j2' });
  getAnalysisStatus.mockResolvedValue({ status: 'failed', steps: steps(['failed']), progress: 0, error: { status: 422, message: 'Left Eye: This does not look like a fundus photo' } });
  renderAt();
  await tick();
  expect(await screen.findByText('Image rejected')).toBeInTheDocument();
  expect(screen.getByText(/does not look like a fundus photo/)).toBeInTheDocument();
  await tick(5000);
  expect(screen.queryByText('RESULTS PAGE')).not.toBeInTheDocument();
  expect(await loadResult()).toBeUndefined();
});

test('a network failure shows an error, not a fabricated report', async () => {
  startAnalysis.mockRejectedValue(new Error('Network Error'));
  renderAt();
  await tick();
  expect(await screen.findByText('Cannot reach the OcuScan server')).toBeInTheDocument();
  expect(await loadResult()).toBeUndefined();
});

test('a busy server is reported as busy', async () => {
  startAnalysis.mockRejectedValue({ response: { status: 503, data: { error: 'Server busy: 16 scans queued' } } });
  renderAt();
  await tick();
  expect(await screen.findByText('Server busy')).toBeInTheDocument();
});

test('refreshing during an analysis resumes it instead of starting another', async () => {
  await saveJob({ id: 'running-job' });
  getAnalysisStatus.mockResolvedValue({ status: 'running', steps: steps(['done', 'done', 'running']), detail: 'Right eye: optic disc and cup', progress: 0.6 });
  renderAt();
  await tick();
  expect(await screen.findByText('Right eye: optic disc and cup')).toBeInTheDocument();
  expect(getAnalysisStatus).toHaveBeenCalledWith('running-job');
  expect(startAnalysis).not.toHaveBeenCalled();
});

test('opening the page without checked images goes back to capture and sends nothing', async () => {
  await saveEye('left', { file: new File(['x'], 'l.png'), validation: { valid: false }, source: 'upload' });
  renderAt();
  await tick();
  expect(await screen.findByText('CAPTURE PAGE')).toBeInTheDocument();
  expect(startAnalysis).not.toHaveBeenCalled();
});

test('sample photos are sent as a demo scan', async () => {
  await saveEye('left', { file: new File(['x'], 'sample_dr_left.png', { type: 'image/png' }), validation: ok, source: 'sample' });
  await saveForm({ age: 50, gender: 'male', smoking: 'never', alcohol: 'never', family_history: false, diabetes: false });
  startAnalysis.mockResolvedValue({ job_id: 'j3' });
  getAnalysisStatus.mockResolvedValue({ status: 'running', steps: steps([]), progress: 0 });
  renderAt();
  await tick();
  expect(startAnalysis).toHaveBeenCalled();
  expect(startAnalysis.mock.calls[0][0].get('is_demo')).toBe('true');
});

test('history answers and cholesterol are sent; "not known" is left out', async () => {
  await saveForm({
    age: 61, gender: 'female', smoking: 'never', alcohol: 'never', family_history: false, diabetes: false,
    cholesterol: '212', cvd_history: 'no', proteinuria: 'not_known', anaemia: 'yes',
  });
  startAnalysis.mockResolvedValue({ job_id: 'j4' });
  getAnalysisStatus.mockResolvedValue({ status: 'running', steps: steps([]), progress: 0 });
  renderAt();
  await tick();
  const sent = startAnalysis.mock.calls[0][0];
  expect(sent.get('cholesterol')).toBe('212');
  expect(sent.get('cvd_history')).toBe('no');
  expect(sent.get('anaemia')).toBe('yes');
  expect(sent.has('proteinuria')).toBe(false);
});
