import { render, screen, act } from '@testing-library/react';
import { MemoryRouter, Routes, Route } from 'react-router-dom';
import Analysing from './Analysing';
import { runPredictPipeline } from '../services/api';

jest.mock('../services/api', () => ({ runPredictPipeline: jest.fn() }));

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

beforeEach(() => {
  jest.useFakeTimers();
  runPredictPipeline.mockReset();
  window.ocuScanResults = null;
  window.leftEyeFile = new File(['x'], 'l.png', { type: 'image/png' });
  window.rightEyeFile = new File(['x'], 'r.png', { type: 'image/png' });
  window.ocuScanFormData = { age: 50, gender: 'male', smoking: 'never', alcohol: 'never', family_history: false, diabetes: false };
});

afterEach(() => jest.useRealTimers());

test('a rejected image shows the server reason and never produces a result', async () => {
  runPredictPipeline.mockRejectedValue({ response: { status: 422, data: { error: 'Left Eye: This does not look like a fundus photo' } } });
  renderAt();
  await act(async () => { jest.advanceTimersByTime(10); });
  expect(await screen.findByText('Image rejected')).toBeInTheDocument();
  expect(screen.getByText(/does not look like a fundus photo/)).toBeInTheDocument();
  await act(async () => { jest.advanceTimersByTime(5000); });
  expect(screen.queryByText('RESULTS PAGE')).not.toBeInTheDocument();
  expect(window.ocuScanResults).toBeNull();
});

test('a network failure shows an error, not a fabricated report', async () => {
  runPredictPipeline.mockRejectedValue(new Error('Network Error'));
  renderAt();
  await act(async () => { jest.advanceTimersByTime(10); });
  expect(await screen.findByText('Cannot reach the OcuScan server')).toBeInTheDocument();
  expect(window.ocuScanResults).toBeNull();
});

test('opening the page without images goes back to capture and sends nothing', async () => {
  window.leftEyeFile = null;
  renderAt();
  await act(async () => { jest.advanceTimersByTime(10); });
  expect(screen.getByText('CAPTURE PAGE')).toBeInTheDocument();
  expect(runPredictPipeline).not.toHaveBeenCalled();
});

test('a successful analysis goes to results with the server data', async () => {
  const data = { triage_summary: { badge: 'NORMAL' } };
  runPredictPipeline.mockResolvedValue(data);
  renderAt();
  await act(async () => { jest.advanceTimersByTime(10); });
  await act(async () => { jest.advanceTimersByTime(1000); });
  expect(screen.getByText('RESULTS PAGE')).toBeInTheDocument();
  expect(window.ocuScanResults).toBe(data);
  expect(runPredictPipeline).toHaveBeenCalledTimes(1);
});
