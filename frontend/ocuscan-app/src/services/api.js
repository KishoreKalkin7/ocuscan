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
 * Executes full clinical multimodal AI pipeline (Bilateral Fundus + EHR).
 */
export async function runPredictPipeline(formData) {
  const response = await client.post('/predict', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
}

/**
 * Retrieves past patient screening records.
 */
export async function getDiagnosticReports(searchQuery = '') {
  const url = searchQuery ? `/api/reports?q=${encodeURIComponent(searchQuery)}` : '/api/reports';
  const response = await client.get(url);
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
 * Retrieves aggregate clinical statistics for the registry view.
 */
export async function getClinicalStats() {
  const response = await client.get('/api/stats');
  return response.data;
}

export default client;
