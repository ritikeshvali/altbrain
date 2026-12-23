import React, { useState } from 'react';
import { api, json } from './api';

const EXAMPLE = 'orders-gold notebook failed on the nightly run (service: orders-gold, date: 2026-12-01)';

export default function OnCall() {
  const [alertText, setAlertText] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const run = async () => {
    setLoading(true);
    setResult(null);
    setError('');
    try {
      const res = await api('/diagnose', json({ alert: alertText }));
      setResult(await res.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-white rounded-lg shadow p-6 mt-6">
      <h2 className="text-lg font-semibold mb-1">Diagnose an alert</h2>
      <p className="text-sm text-gray-500 mb-4">
        Reads the sample logs and the Fabric docs, then answers with sources.{' '}
        <button onClick={() => setAlertText(EXAMPLE)} className="text-blue-600 hover:underline">
          Use an example
        </button>
      </p>
      <textarea
        aria-label="Alert text"
        value={alertText}
        onChange={(e) => setAlertText(e.target.value)}
        placeholder="Paste the alert, with the service name"
        className="w-full h-20 p-3 border rounded-lg mb-4 focus:outline-none focus:ring-2 focus:ring-blue-500"
      />
      <button
        onClick={run}
        disabled={loading || alertText.trim().length < 3}
        className="w-full py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-300 font-medium"
      >
        {loading ? 'Investigating...' : 'Diagnose'}
      </button>

      {error && <p role="alert" className="mt-4 text-sm text-red-600">{error}</p>}

      {result && (
        <div className="mt-6 p-4 bg-gray-50 rounded-lg text-sm break-words text-gray-800 space-y-3">
          {result.needs_human && (
            <p className="font-medium text-amber-700">Needs a human{result.missing ? `: ${result.missing}` : ''}</p>
          )}
          <p><span className="font-semibold">Cause: </span>{result.root_cause}</p>
          {result.fix_steps.length > 0 && (
            <ol className="list-decimal ml-5 space-y-1">
              {result.fix_steps.map((s, i) => <li key={i}>{s}</li>)}
            </ol>
          )}
          {result.sources.length > 0 && (
            <ul className="text-gray-700 space-y-2">
              {result.sources.map((s) => (
                <li key={s.id + s.quote}>
                  <q>{s.quote}</q>
                  <div className="text-xs text-gray-500">{s.section} ({s.source})</div>
                </li>
              ))}
            </ul>
          )}
          <p className="text-xs text-gray-500">
            Logs: {result.log_ids.join(', ') || 'none'} | {result.usage.tool_calls} tool calls |{' '}
            {(result.usage.ms / 1000).toFixed(1)} s |{' '}
            {result.usage.cost_usd == null ? 'cost unknown' : `$${result.usage.cost_usd.toFixed(4)}`} | trace {result.trace_id}
          </p>
        </div>
      )}
    </div>
  );
}
