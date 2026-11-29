import { type FormEvent, useCallback, useEffect, useRef, useState } from 'react';
import { z } from 'zod';

const AuthSchema = z.object({
  state: z.enum(['signed_in', 'signed_out', 'not_required', 'unavailable']),
  message: z.string().nullable(),
});
const StatusSchema = z.object({
  base_model: z.string(),
  frontier_model: z.string().nullable(),
  frontier_provider: z.enum(['codex', 'openai-compatible']),
  auth: AuthSchema,
});
const LoginSchema = z.object({
  verification_url: z.url().refine((url) => new URL(url).protocol === 'https:'),
  user_code: z.string().min(1),
});
const CodexModelsSchema = z.array(z.object({
  id: z.string().min(1),
  display_name: z.string(),
  is_default: z.boolean(),
}));
const SegmentSchema = z.discriminatedUnion('kind', [
  z.object({ kind: z.literal('frontier'), text: z.string() }),
  z.object({
    kind: z.enum(['base', 'user']),
    text: z.string(),
    source_id: z.number().int().nonnegative(),
    start: z.number().int().nonnegative(),
    end: z.number().int().nonnegative(),
  }),
]);
const ProvenanceSchema = z.object({
  base_token_fraction: z.number(),
  frontier_token_fraction: z.number(),
  user_token_fraction: z.number(),
  exact_copied_byte_fraction: z.number(),
  boundary_straddling_tokens: z.number().int(),
  selected_spans: z.number().int(),
  sample_utilization_rate: z.number().nullable(),
});
const RunEventSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('sampling'), call: z.number().int(), prompt: z.string(), n: z.number().int(), temperature: z.number(), max_tokens: z.number().int() }),
  z.object({ type: z.literal('samples'), call: z.number().int(), samples: z.array(z.object({ id: z.number().int(), text: z.string() })) }),
  z.object({ type: z.literal('checked'), copy_rate: z.number(), copied_tokens: z.number().int(), total_tokens: z.number().int() }),
  z.object({
    type: z.literal('result'), text: z.string(), copy_rate: z.number(), copied_tokens: z.number().int(), total_tokens: z.number().int(),
    sample_calls: z.number().int(), segments: z.array(SegmentSchema),
    provenance: ProvenanceSchema.optional(),
  }),
  z.object({ type: z.literal('error'), message: z.string() }),
]);
type Status = z.infer<typeof StatusSchema>;
type Login = z.infer<typeof LoginSchema>;
type CodexModel = z.infer<typeof CodexModelsSchema>[number];
type Event = z.infer<typeof RunEventSchema>;
type Result = Extract<Event, { type: 'result' }> & { copyTarget: number };

const MODEL_STORAGE_KEY = 'thecla.codexModel';

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'An unexpected error occurred.';
}

async function readError(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (typeof body === 'object' && body !== null && 'detail' in body && typeof body.detail === 'string') return body.detail;
  } catch { /* The response may not contain JSON. */ }
  return `Request failed (${response.status}).`;
}
function waitForPoll(signal: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    let timer: number | undefined;
    const onAbort = () => {
      if (timer !== undefined) window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, 2000);
    signal.addEventListener('abort', onAbort, { once: true });
    if (signal.aborted) onAbort();
  });
}

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [statusError, setStatusError] = useState('');
  const [models, setModels] = useState<CodexModel[] | null>(null);
  const [modelsError, setModelsError] = useState('');
  const [modelListAttempt, setModelListAttempt] = useState(0);
  const [modelChoice, setModelChoice] = useState(() => {
    try { return window.localStorage.getItem(MODEL_STORAGE_KEY) ?? ''; } catch { return ''; }
  });
  const [brief, setBrief] = useState('');
  const [context, setContext] = useState('');
  const [copyTarget, setCopyTarget] = useState(0.7);
  const [sampleBudget, setSampleBudget] = useState(30);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<Event[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [runError, setRunError] = useState('');
  const [login, setLogin] = useState<Login | null>(null);
  const [loginError, setLoginError] = useState('');
  const [polling, setPolling] = useState(false);
  const [copied, setCopied] = useState(false);
  const latestEvent = progress.at(-1);
  const runningStatus = latestEvent?.type === 'sampling'
    ? `Sampling local model · call ${latestEvent.call}…`
    : latestEvent ? 'Reviewing draft sources…' : 'Preparing draft…';
  const controllerRef = useRef<AbortController | null>(null);
  const requestId = useRef(0);
  const loginControllerRef = useRef<AbortController | null>(null);
  const codexReady = status?.frontier_provider === 'codex' && status.auth.state === 'signed_in';
  const selectedModel = codexReady && models?.some((model) => model.id === modelChoice)
    ? modelChoice : '';
  const loadingModels = codexReady && models === null && !modelsError;
  const configuredModel = status?.frontier_model;
  const defaultModelName = configuredModel
    ? models?.find((model) => model.id === configuredModel)?.display_name || configuredModel
    : models?.find((model) => model.is_default)?.display_name;

  const refreshStatus = useCallback(async (signal?: AbortSignal) => {
    const response = await fetch('/api/status', { signal });
    if (!response.ok) throw new Error(await readError(response));
    const payload: unknown = await response.json();
    return StatusSchema.parse(payload);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refreshStatus(controller.signal).then((data) => {
      setStatus(data);
      setStatusError('');
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setStatusError(errorMessage(error));
    });
    return () => controller.abort();
  }, [refreshStatus]);

  useEffect(() => () => {
    controllerRef.current?.abort();
    loginControllerRef.current?.abort();
  }, []);

  useEffect(() => {
    if (!codexReady) return;
    const controller = new AbortController();
    const loadModels = async () => {
      try {
        const response = await fetch('/api/codex/models', { signal: controller.signal });
        if (!response.ok) throw new Error(await readError(response));
        const catalog = CodexModelsSchema.parse(await response.json());
        if (!controller.signal.aborted) setModels(catalog);
      } catch (error) {
        if (!controller.signal.aborted) setModelsError(errorMessage(error));
      }
    };
    void loadModels();
    return () => controller.abort();
  }, [codexReady, modelListAttempt]);

  const selectModel = (model: string) => {
    setModelChoice(model);
    try {
      if (model) window.localStorage.setItem(MODEL_STORAGE_KEY, model);
      else window.localStorage.removeItem(MODEL_STORAGE_KEY);
    } catch { /* Keep the choice in this tab if storage is unavailable. */ }
  };

  const beginLogin = async () => {
    loginControllerRef.current?.abort();
    const controller = new AbortController();
    loginControllerRef.current = controller;
    setLoginError('');
    setLogin(null);
    setPolling(true);
    try {
      const response = await fetch('/api/auth/login', { method: 'POST', signal: controller.signal });
      if (!response.ok) throw new Error(await readError(response));
      const payload: unknown = await response.json();
      const loginData = LoginSchema.parse(payload);
      setLogin(loginData);
      const deadline = Date.now() + 5 * 60_000;
      while (Date.now() < deadline && !controller.signal.aborted) {
        await waitForPoll(controller.signal);
        const nextStatus = await refreshStatus(controller.signal);
        setStatus(nextStatus);
        if (nextStatus.auth.state === 'signed_in') {
          setPolling(false);
          setLogin(null);
          return;
        }
      }
      if (!controller.signal.aborted) {
        setPolling(false);
        setLoginError('Sign-in was not detected yet. You can keep this page open and try again.');
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        setPolling(false);
        setLoginError(errorMessage(error));
      }
    }
  };

  const cancelRun = () => {
    requestId.current += 1;
    controllerRef.current?.abort();
    controllerRef.current = null;
    setRunning(false);
  };

  const startRun = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    cancelRun();
    const id = requestId.current + 1;
    requestId.current = id;
    const controller = new AbortController();
    controllerRef.current = controller;
    setRunning(true);
    setProgress([]);
    setResult(null);
    setRunError('');
    setCopied(false);
    try {
      const response = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          brief, context, copy_target: copyTarget, sample_budget: sampleBudget,
          codex_model: selectedModel || undefined,
        }),
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(await readError(response));
      if (!response.body) throw new Error('The server returned an empty response stream.');
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let receivedResult = false;
      const consume = (line: string) => {
        if (controller.signal.aborted || requestId.current !== id || !line.trim()) return;
        let raw: unknown;
        try { raw = JSON.parse(line); } catch { throw new Error('The server sent a malformed progress line.'); }
        const parsed = RunEventSchema.safeParse(raw);
        if (!parsed.success) throw new Error('The server sent a progress event in an unexpected format.');
        const item = parsed.data;
        if (item.type === 'error') throw new Error(item.message);
        if (item.type === 'result') {
          receivedResult = true;
          setResult({ ...item, copyTarget });
        }
        setProgress((items) => [...items, item]);
      };
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() ?? '';
          for (const line of lines) consume(line.replace(/\r$/, ''));
        }
        buffer += decoder.decode();
        if (buffer.trim()) consume(buffer.replace(/\r$/, ''));
      } finally {
        reader.releaseLock();
      }
      if (!receivedResult) throw new Error('The response ended before a complete result was received.');
    } catch (error) {
      if (!controller.signal.aborted && requestId.current === id) {
        setRunError(errorMessage(error));
        controller.abort();
      }
    } finally {
      if (requestId.current === id) {
        setRunning(false);
        controllerRef.current = null;
      }
    }
  };

  const copyDraft = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setRunError('Clipboard access was unavailable. Select and copy the draft manually.');
    }
  };

  const canSignIn = status?.frontier_provider === 'codex' && status.auth.state !== 'signed_in' && status.auth.state !== 'not_required';
  const busy = running || polling;

  return (
    <>
      <header className="topbar">
        <div className="shell topbar-inner">
          <h1 className="wordmark"><a href="#workspace">thecla</a></h1>
          <dl className="model-strip" aria-label="Model configuration">
            <div><dt>Local model</dt><dd>{status?.base_model ?? (statusError ? 'Unavailable' : 'Connecting…')}</dd></div>
            {codexReady ? (
              <div>
                <dt><label htmlFor="codex-model">Codex model</label></dt>
                <dd>
                  <select id="codex-model" className="model-select" value={selectedModel}
                    disabled={running || !models?.length} onChange={(event) => selectModel(event.target.value)}>
                    <option value="">{loadingModels ? 'Loading models…' : defaultModelName ? `Default (${defaultModelName})` : 'Codex default'}</option>
                    {models?.map((model) => <option key={model.id} value={model.id}>{model.display_name || model.id}</option>)}
                  </select>
                </dd>
              </div>
            ) : (
              <div><dt>Frontier</dt><dd>{status?.frontier_model ?? (status ? 'Codex default' : statusError ? 'Unavailable' : 'Connecting…')}</dd></div>
            )}
          </dl>
        </div>
      </header>

      <main className="shell" id="workspace">
        {(statusError || status?.auth.message) && <div className={`notice ${statusError ? 'notice-error' : ''}`} role={statusError ? 'alert' : 'status'}>
          {statusError ? <>Could not reach the service: {statusError} <button type="button" className="text-button" onClick={() => void refreshStatus().then(setStatus).then(() => setStatusError('')).catch((e: unknown) => setStatusError(errorMessage(e)))}>Retry</button></> : status?.auth.message}
        </div>}

        {codexReady && modelsError && <div className="notice notice-error" role="alert">
          Could not load Codex models. {modelsError} <button type="button" className="text-button" onClick={() => {
            setModelsError('');
            setModelListAttempt((attempt) => attempt + 1);
          }}>Retry</button>
        </div>}

        {canSignIn && <section className="signin-card" aria-labelledby="signin-title">
          <div className="signin-copy"><h2 id="signin-title">Connect Codex</h2>
            {login && <div className="device-code"><code>{login.user_code}</code><a href={login.verification_url} target="_blank" rel="noreferrer">Open sign-in page</a></div>}
            {loginError && <p className="inline-error" role="alert">{loginError}</p>}
          </div>
          <div className="signin-action">
            {polling ? <>
              <span className="spinner" aria-hidden="true" />
              <span role="status">{login ? 'Waiting for sign-in…' : 'Connecting…'}</span>
              <button className="text-button" type="button" onClick={() => {
                loginControllerRef.current?.abort();
                setLogin(null);
                setPolling(false);
              }}>Cancel</button>
            </> : <button className="button button-primary" type="button" onClick={() => void beginLogin()}>
              Sign in
            </button>}
          </div>
        </section>}

        <div className="workspace">
          <section className="compose" aria-labelledby="compose-title">
            <h2 className="section-title" id="compose-title"><label htmlFor="brief">Prompt</label></h2>
            <form onSubmit={(event) => void startRun(event)}>
              <textarea id="brief" className="brief-input" rows={5} maxLength={10000} required value={brief} onChange={(event) => setBrief(event.target.value)} placeholder="What do you want to write?" />
              <div className="field-meta"><span>{brief.length.toLocaleString()} / 10,000</span></div>
              <label htmlFor="context" className="source-label">Source material <span className="optional">Optional</span></label>
              <textarea id="context" rows={4} maxLength={30000} value={context} onChange={(event) => setContext(event.target.value)} placeholder="Paste notes or a draft" />
              <p className="privacy-note">Prompt and source material are sent to the frontier provider.</p>
              <div className="form-actions">
                <button type="button" className="text-button advanced-toggle" aria-expanded={advancedOpen} onClick={() => setAdvancedOpen((open) => !open)}>
                  <span aria-hidden="true">{advancedOpen ? '−' : '+'}</span> Advanced
                </button>
                {!running ? <button className="button button-primary run-button" type="submit" disabled={!brief.trim() || busy || loadingModels || (status !== null && !statusError && canSignIn)}>Generate</button> : <button className="button button-outline run-button" type="button" onClick={cancelRun}>Stop</button>}
              </div>
              {advancedOpen && <div className="settings-grid">
                <div><label htmlFor="copy-target">Copy target <strong>{Math.round(copyTarget * 100)}%</strong></label><input id="copy-target" type="range" min="0" max="1" step="0.05" value={copyTarget} onChange={(event) => setCopyTarget(Number(event.target.value))} /></div>
                <div><label htmlFor="sample-budget">Sample calls <strong>{sampleBudget}</strong></label><input id="sample-budget" type="number" min="1" max="30" step="1" value={sampleBudget} onChange={(event) => setSampleBudget(Math.max(1, Math.min(30, Number(event.target.value) || 1)))} /></div>
              </div>}
            </form>
          </section>

          <section className="output" aria-labelledby="output-title">
            <h2 className="section-title" id="output-title">Draft</h2>
            {runError && <div className="run-error" role="alert"><strong>Couldn’t generate draft</strong><span>{runError}</span></div>}
            <p className="draft-status" role="status">{running ? runningStatus : result ? 'Draft ready' : progress.length && !runError ? 'Generation stopped' : ''}</p>
            {!result && !running && !progress.length && !runError && <p className="empty-state">Your draft will appear here.</p>}
            {result && <>
              <div className="metrics" aria-label="Verified copy metrics">
                <div className="metric-primary"><span>Copy rate</span><strong>{formatPercent(result.copy_rate)}</strong><small>{result.copied_tokens} / {result.total_tokens} tokens</small></div>
                <div className="metric-secondary"><span>Sample calls</span><strong>{result.sample_calls}</strong></div>
              </div>
              {result.copy_rate < result.copyTarget && <p className="draft-status">Copy rate fell short of the {formatPercent(result.copyTarget)} target.</p>}
              <article className="draft-text" aria-label="Generated draft">{result.text}</article>
              <div className="draft-footer"><button className="button button-outline" type="button" onClick={() => void copyDraft()}>{copied ? 'Copied' : 'Copy'}</button></div>
              <details className="provenance"><summary>Provenance</summary>
                <div className="provenance-legend"><span><i className="legend-frontier" />Frontier-generated</span><span><i className="legend-base" />Local-model sample</span><span><i className="legend-user" />Your supplied text</span></div>
                {result.provenance && <dl className="provenance-stats">
                  <div><dt>Frontier share</dt><dd>{formatPercent(result.provenance.frontier_token_fraction)}</dd></div>
                  <div><dt>Local model share</dt><dd>{formatPercent(result.provenance.base_token_fraction)}</dd></div>
                  <div><dt>Supplied text share</dt><dd>{formatPercent(result.provenance.user_token_fraction)}</dd></div>
                  <div><dt>Copied bytes</dt><dd>{formatPercent(result.provenance.exact_copied_byte_fraction)}</dd></div>
                  <div><dt>Selected passages</dt><dd>{result.provenance.selected_spans}</dd></div>
                  <div><dt>Tokens crossing passage boundaries</dt><dd>{result.provenance.boundary_straddling_tokens}</dd></div>
                  {result.provenance.sample_utilization_rate !== null && (
                    <div><dt>Samples used</dt><dd>{formatPercent(result.provenance.sample_utilization_rate)}</dd></div>
                  )}
                </dl>}
                {result.segments.length ? (
                  <ol className="segment-list">
                    {result.segments.map((segment, index) => {
                      const kindLabel = segment.kind === 'frontier'
                        ? 'Generated'
                        : segment.kind === 'base'
                          ? `Sample ${segment.source_id}`
                          : segment.source_id === 0
                            ? 'Prompt'
                            : 'Source material';
                      return (
                        <li className={`segment segment-${segment.kind}`} key={`${segment.kind}-${index}`}>
                          <div className="segment-meta">
                            <strong>{kindLabel}</strong>
                            {segment.kind !== 'frontier' && (
                            <span>{segment.start}–{segment.end}</span>
                            )}
                          </div>
                          <p>{segment.text}</p>
                        </li>
                      );
                    })}
                  </ol>
                ) : <p className="no-provenance">No passage-level segments were provided for this result.</p>}
              </details>
            </>}
            {progress.length > 0 && <details className="progress-box" open={!result}>
              <summary>Generation details</summary>
              {progress.map((item, index) => {
                if (item.type === 'sampling') {
                  return (
                    <div className="sample-group" key={`sampling-${index}`}>
                      <p className="progress-line">Sample {item.call} · {item.n} candidates</p>
                      <details>
                        <summary>Prompt {item.call}</summary>
                        <p className="sample-prompt">{item.prompt}</p>
                      </details>
                    </div>
                  );
                }
                if (item.type === 'samples') {
                  return (
                    <div className="sample-group" key={`samples-${index}`}>
                      <p className="progress-line">
                        Sample {item.call} · {item.samples.length ? `${item.samples.length} new` : 'No new'} continuation{item.samples.length === 1 ? '' : 's'}
                      </p>
                      {item.samples.length > 0 && (
                        <details>
                          <summary>Samples</summary>
                          <ul className="sample-list">
                            {item.samples.map((sample) => (
                              <li key={`${item.call}-${sample.id}`}><span>#{sample.id}</span>{sample.text}</li>
                            ))}
                          </ul>
                        </details>
                      )}
                    </div>
                  );
                }
                if (item.type === 'checked') {
                  return (
                    <p className="progress-line" key={`checked-${index}`}>
                      Copy rate · {formatPercent(item.copy_rate)}
                    </p>
                  );
                }
                return null;
              })}
            </details>}
          </section>
        </div>
      </main>
    </>
  );
}

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}
