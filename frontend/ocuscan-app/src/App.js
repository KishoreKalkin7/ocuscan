import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Landing from './pages/Landing';
import Capture from './pages/Capture';
import Form from './pages/Form';
import Analysing from './pages/Analysing';
import Results from './pages/Results';
import History from './pages/History';

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/capture" element={<Capture />} />
        <Route path="/form" element={<Form />} />
        <Route path="/analysing" element={<Analysing />} />
        <Route path="/results" element={<Results />} />
        <Route path="/history" element={<History />} />
      </Routes>
      <footer className="research-footer" role="contentinfo">
        <p>
          Research use only. OcuScan is a research prototype, not a medical device: it is not cleared or
          approved by the FDA or any regulator, has not been clinically validated, and must not be used for
          diagnosis or treatment decisions.
        </p>
      </footer>
    </Router>
  );
}

export default App;