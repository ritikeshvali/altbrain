const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000';
const KEY = 'altbrain-token';

let token = '';
try { token = window.localStorage.getItem(KEY) || ''; } catch (err) { /* storage blocked: ask each visit */ }

export function setToken(value) {
  token = value.trim();
  try { window.localStorage.setItem(KEY, token); } catch (err) { /* same */ }
}

// Fetch with the access token. Any failure becomes an Error with a readable message.
export async function api(path, options = {}) {
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: { ...options.headers, ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    });
  } catch (err) {
    throw new Error("Can't reach the server. Is the backend running?");
  }
  if (res.ok) return res;
  let detail = '';
  try { detail = (await res.json()).detail; } catch (err) { /* not JSON */ }
  const error = new Error(
    res.status === 429 ? 'Too many requests. Wait a minute and try again.'
      : typeof detail === 'string' && detail ? detail : `Server error (${res.status})`
  );
  error.status = res.status;
  throw error;
}

export const json = (body) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});
