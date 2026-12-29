import React, { useRef, useState } from 'react';

const R = 50;
const CIRC = 2 * Math.PI * R;

/**
 * Circular fundus field. Shows a photo (or children) inside a black disc,
 * with a status ring around it: idle, checking (sweeping), passed or rejected.
 * With onFile it is also a drop target and file picker.
 */
function Aperture({ src, alt = '', state = 'idle', onFile, accept, label, children, className = '' }) {
  const input = useRef(null);
  const [dragging, setDragging] = useState(false);
  const interactive = Boolean(onFile);

  const ringColour = {
    idle: dragging ? 'var(--ink)' : 'var(--line-strong)',
    checking: 'var(--ink)',
    passed: 'var(--pass)',
    rejected: 'var(--refer)',
  }[state];

  const open = () => input.current && input.current.click();

  const handlers = interactive ? {
    role: 'button',
    tabIndex: 0,
    'aria-label': label,
    onClick: open,
    onKeyDown: (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        open();
      }
    },
    onDragOver: (e) => { e.preventDefault(); setDragging(true); },
    onDragLeave: () => setDragging(false),
    onDrop: (e) => {
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) onFile(file);
    },
  } : {};

  return (
    <div className={`aperture-wrap ${className}`} data-state={state} data-dragging={dragging || undefined}>
      <div className={`aperture ${interactive ? 'aperture-input' : ''}`} {...handlers}>
        {src ? <img src={src} alt={alt} draggable={false} /> : children}
      </div>
      <svg className={`aperture-ring ${state === 'checking' ? 'is-checking' : ''}`} viewBox="-4 -4 108 108" aria-hidden="true">
        <circle
          cx="50" cy="50" r={R}
          stroke={ringColour}
          strokeDasharray={state === 'idle' ? '1.2 2.4' : state === 'checking' ? `${CIRC * 0.22} ${CIRC}` : `${CIRC} ${CIRC}`}
          strokeWidth={state === 'idle' ? 0.45 : 0.9}
          strokeLinecap="round"
          transform="rotate(-90 50 50)"
        />
      </svg>
      {interactive && (
        <input
          ref={input}
          type="file"
          accept={accept}
          className="sr-only"
          tabIndex={-1}
          aria-label={label}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onFile(file);
            e.target.value = '';
          }}
        />
      )}
    </div>
  );
}

export default Aperture;
