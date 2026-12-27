export function ErrorNote({ error, retry }) {
  return (
    <div className="notice" role="alert">
      <b>Couldn't load this view</b>
      <p>{error.message}</p>
      <button type="button" className="btn" onClick={retry}>Try again</button>
    </div>
  );
}

export function Skeleton({ lines = 6 }) {
  return (
    <div className="skeleton" aria-busy="true" aria-label="Loading">
      {Array.from({ length: lines }, (_, i) => <i key={i} style={{ width: `${[60, 100, 88, 100, 72, 94][i % 6]}%` }} />)}
    </div>
  );
}

export function Stats({ rows }) {
  return <dl className="stats">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>;
}

export function Key({ color, ring, children }) {
  return <li><i className={ring ? `key-dot ${ring}` : "key-dot"} style={{ background: color }} />{children}</li>;
}
