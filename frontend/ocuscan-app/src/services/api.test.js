jest.mock('axios', () => {
  const instance = { post: jest.fn(), get: jest.fn(), delete: jest.fn() };
  return { __esModule: true, default: { create: () => instance }, instance };
});

// eslint-disable-next-line import/first
import { validateScanImage } from './api';
// eslint-disable-next-line import/first
import axios from 'axios';

test('image check fails closed when the server is unreachable', async () => {
  const client = axios.create();
  client.post.mockRejectedValue(new Error('Network Error'));
  const result = await validateScanImage(new File(['x'], 'eye.png'));
  expect(result.valid).toBe(false);
  expect(result.unchecked).toBe(true);
});

test('image check passes through the server verdict', async () => {
  const client = axios.create();
  client.post.mockResolvedValue({ data: { valid: false, reason: 'not a fundus photo' } });
  const result = await validateScanImage(new File(['x'], 'eye.png'));
  expect(result).toEqual({ valid: false, reason: 'not a fundus photo' });
});
