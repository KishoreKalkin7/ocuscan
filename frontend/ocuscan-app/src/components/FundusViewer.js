import React, { useCallback, useRef, useState } from 'react';

/**
 * Retinal viewer with a filter wheel, like a retinal camera's.
 *
 * layers: [{ key, label, src, swatch, legend: [{ colour, label }], note }]
 * The first layer is the plain photo. In lens mode the chosen layer shows
 * through a lens that follows the pointer (or arrow keys); in full mode it
 * replaces the photo.
 */
function FundusViewer({
  layers,
  value,
  onChange,
  mode = 'lens',
  initialLens = { x: 50, y: 50 },
  lensRadius = 22,
  arc = true,
  stacked = false,
  label = 'Show',
  stageLabel,
  headerControls,
}) {
  const stage = useRef(null);
  const [lens, setLens] = useState(initialLens);
  const [internal, setInternal] = useState(layers[1]?.key || layers[0]?.key);
  const current = value ?? internal;
  const select = (key) => (onChange ? onChange(key) : setInternal(key));
  const base = layers[0];
  const active = layers.find((l) => l.key === current) || base;
  const isBase = active.key === base.key;

  const moveTo = useCallback((clientX, clientY) => {
    const r = stage.current?.getBoundingClientRect();
    if (!r || !r.width) return;
    const x = Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100));
    const y = Math.min(100, Math.max(0, ((clientY - r.top) / r.height) * 100));
    setLens({ x, y });
  }, []);

  const onKeyDown = (e) => {
    const step = e.shiftKey ? 10 : 3;
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (!d || mode !== 'lens') return;
    e.preventDefault();
    setLens((l) => ({ x: Math.min(100, Math.max(0, l.x + d[0])), y: Math.min(100, Math.max(0, l.y + d[1])) }));
  };

  // Stops follow the rim of the aperture: x offset grows towards the middle.
  const n = layers.length;
  const arcX = (i) => {
    if (!arc || n < 3) return 0;
    const t = (i / (n - 1)) * 2 - 1; // -1..1
    return `${Math.round(Math.cos((t * Math.PI) / 2.6) * 26)}px`;
  };

  return (
    <div className={`viewer ${arc ? 'viewer-arc' : ''} ${stacked ? 'viewer-stacked' : ''}`}>
      <div>
        {headerControls && <div className="viewer-controls no-print">{headerControls}</div>}
        <div className="aperture-wrap">
          <div
            ref={stage}
            className="aperture viewer-stage"
            data-mode={mode}
            data-layer-is-base={isBase}
            style={{ '--lx': `${lens.x}%`, '--ly': `${lens.y}%`, '--lens-r': `${lensRadius}%` }}
            tabIndex={mode === 'lens' && !isBase ? 0 : -1}
            role="group"
            aria-label={stageLabel || `Retinal photo showing ${active.label.toLowerCase()}`}
            aria-roledescription={mode === 'lens' ? 'Lens viewer: move the pointer or use arrow keys' : undefined}
            onPointerMove={(e) => mode === 'lens' && moveTo(e.clientX, e.clientY)}
            onPointerDown={(e) => mode === 'lens' && moveTo(e.clientX, e.clientY)}
            onKeyDown={onKeyDown}
          >
            {base.src ? <img src={base.src} alt="" draggable={false} /> : <p className="viewer-missing">Photo not available.</p>}
            {!isBase && active.src && (
              <img className="viewer-layer" src={active.src} alt={`${active.label} layer`} draggable={false} />
            )}
            <span className="viewer-lens" aria-hidden="true" />
          </div>
        </div>
        <div className="viewer-caption" aria-live="polite">
          {!isBase && !active.src && <p role="status">This layer is not available for this report.</p>}
          {active.legend?.length > 0 && (
            <ul className="legend">
              {active.legend.map((l) => (
                <li key={l.label}><i style={{ background: l.colour }} />{l.label}</li>
              ))}
            </ul>
          )}
          {active.note && <p>{active.note}</p>}
        </div>
      </div>

      <fieldset className="wheel no-print">
        <legend>{label}</legend>
        <div className="wheel-stops">
          {layers.map((l, i) => (
            <label key={l.key} className="wheel-stop" style={{ '--arc-x': arcX(i) }}>
              <input
                type="radio"
                name={`layer-${stageLabel || 'viewer'}`}
                value={l.key}
                checked={current === l.key}
                onChange={() => select(l.key)}
              />
              <span
                className="wheel-swatch"
                style={l.src ? { backgroundImage: `url(${l.src})`, '--swatch-pos': l.swatch || '50% 50%' } : { background: 'var(--paper-sunk)' }}
                aria-hidden="true"
              />
              <span className="wheel-label">{l.label}</span>
            </label>
          ))}
        </div>
      </fieldset>
    </div>
  );
}

export default FundusViewer;
