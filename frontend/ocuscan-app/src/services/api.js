import axios from 'axios';

// Configurable API base URL: reads from .env in production, defaults to 127.0.0.1:8000 locally
export const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://127.0.0.1:8000';

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 45000,
});

/**
 * Validates optical illumination & contrast of retinal fundus scan.
 */
export async function validateScanImage(file) {
  const formData = new FormData();
  formData.append('file', file);
  try {
    const response = await client.post('/validate-image', formData);
    return response.data;
  } catch (error) {
    // Fail closed: if the image could not be checked, it is not accepted.
    console.warn('Image quality check unavailable:', error);
    return {
      valid: false,
      unchecked: true,
      reason: 'Could not reach the OcuScan server to check this image. Start the backend and re-select the image.',
    };
  }
}

/**
 * Runs the whole analysis and waits for the result (no progress).
 */
export async function runPredictPipeline(formData) {
  const response = await client.post('/predict', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

/**
 * Queues an analysis on the server. Returns { job_id }.
 * Poll getAnalysisStatus(job_id) for real progress and the result.
 */
export async function startAnalysis(formData) {
  const response = await client.post('/analyses', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

/**
 * Status of a queued analysis: { status: queued|running|done|failed,
 * steps: [{key, label, status}], detail, progress (0-1), result?, error? }.
 */
export async function getAnalysisStatus(jobId) {
  const response = await client.get(`/analyses/${encodeURIComponent(jobId)}`);
  return response.data;
}

/**
 * Server health and which engines are loaded.
 */
export async function getHealth() {
  const response = await client.get('/health', { timeout: 5000 });
  return response.data;
}

/**
 * Retrieves past patient screening records. Demo records only if includeDemo.
 */
export async function getDiagnosticReports(searchQuery = '', includeDemo = false) {
  const params = new URLSearchParams();
  if (searchQuery) params.set('q', searchQuery);
  if (includeDemo) params.set('include_demo', 'true');
  const qs = params.toString();
  const response = await client.get(qs ? `/api/reports?${qs}` : '/api/reports');
  return response.data;
}

/**
 * Retrieves full diagnostic report JSON by ID.
 */
export async function getReportById(reportId) {
  const response = await client.get(`/api/reports/${reportId}`);
  return response.data;
}

/**
 * Deletes a diagnostic report by ID.
 */
export async function deleteReport(reportId) {
  const response = await client.delete(`/api/reports/${reportId}`);
  return response.data;
}

/**
 * Aggregate statistics for the History page (demo records excluded unless includeDemo).
 */
export async function getClinicalStats(includeDemo = false) {
  const response = await client.get(includeDemo ? '/api/stats?include_demo=true' : '/api/stats');
  return response.data;
}

export default client;
