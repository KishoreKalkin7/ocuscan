// Adds DOM matchers such as toBeInTheDocument() to Jest
import '@testing-library/jest-dom';

// React Router 7 needs TextEncoder, which the jsdom version bundled with
// react-scripts does not provide.
import { TextEncoder, TextDecoder } from 'util';
if (!global.TextEncoder) global.TextEncoder = TextEncoder;
if (!global.TextDecoder) global.TextDecoder = TextDecoder;
