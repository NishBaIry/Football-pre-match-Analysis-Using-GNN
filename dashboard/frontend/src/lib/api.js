import { useCallback, useEffect, useState } from "react";

const cache = new Map();

async function getJSON(url, signal) {
  if (cache.has(url)) return cache.get(url);
  let res;
  try {
    res = await fetch(url, { signal });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error("Can't reach the dashboard server. Check that uvicorn is still running.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `The server returned an error (${res.status}).`);
  }
  const data = await res.json();
  cache.set(url, data);
  return data;
}

/**
 * Fetch JSON for `url`. A newer url aborts the older request, so a slow response
 * can never overwrite the selection made after it. The previous data stays
 * available while the next loads, which lets players glide between shapes.
 */
export function useApi(url) {
  const [state, setState] = useState({ data: null, error: null });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    getJSON(url, ctrl.signal).then(
      (data) => { if (!ctrl.signal.aborted) setState({ data, error: null }); },
      (error) => { if (!ctrl.signal.aborted) setState({ data: null, error }); },
    );
    return () => ctrl.abort();
  }, [url, attempt]);
  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return { ...state, retry };
}
