import { readdir, readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'
import type {
  BaselineEntry,
  ConcurrencyPoint,
  KernelPoint,
  LatestMd,
  ProbeLayer0Point,
  ReceiptDetail,
  ReceiptKind,
  ReceiptStatus,
  ReceiptSummary,
  ResultsSummary,
} from './types.shared.ts'

const SAFE_JSON_FILE = /^[A-Za-z0-9._-]+\.json$/
const MAX_DETAIL_BYTES = 256 * 1024
const HISTORICAL_BASELINE_NOTE =
  'Historical reported baseline — not newly validated for correctness, quality, or full context.'

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const str = (v: unknown): string | null => (typeof v === 'string' && v.trim() ? v.trim() : null)
const rec = (v: unknown): Record<string, unknown> | null =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null

function parseTimestamp(d: Record<string, unknown>, file: string, mtimeMs: number): { ms: number | null; text: string | null } {
  const unix = num(d.timestamp_unix)
  if (unix !== null) {
    const ms = unix > 1e12 ? unix : unix * 1000
    return { ms, text: new Date(ms).toISOString() }
  }
  const ts = str(d.timestamp)
  if (ts) {
    const compact = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$/.exec(ts)
    if (compact) {
      const iso = `${compact[1]}-${compact[2]}-${compact[3]}T${compact[4]}:${compact[5]}:${compact[6]}Z`
      const parsed = Date.parse(iso)
      if (!Number.isNaN(parsed)) return { ms: parsed, text: iso }
    }
    const parsed = Date.parse(ts)
    if (!Number.isNaN(parsed)) return { ms: parsed, text: ts }
  }
  const fromName = /cycle-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})/.exec(file)
  if (fromName) {
    const iso = `${fromName[1]}-${fromName[2]}-${fromName[3]}T${fromName[4]}:${fromName[5]}:${fromName[6]}Z`
    const parsed = Date.parse(iso)
    if (!Number.isNaN(parsed)) return { ms: parsed, text: iso }
  }
  return { ms: mtimeMs, text: new Date(mtimeMs).toISOString() }
}

function extractSweep(rows: unknown): ConcurrencyPoint[] {
  if (!Array.isArray(rows)) return []
  const out: ConcurrencyPoint[] = []
  for (const item of rows) {
    const r = rec(item)
    const c = r ? num(r.concurrency) : null
    if (!r || c === null) continue
    out.push({
      concurrency: c,
      aggregateE2eTps: num(r.aggregate_e2e_tps) ?? num(r.aggregate_tps),
      perStreamE2eTps: num(r.per_stream_e2e_tps) ?? num(r.mean_per_stream_tps),
      meanDecodeTps: num(r.mean_decode_tps) ?? num(r.decode_tps),
      meanTtftMs: num(r.mean_ttft_ms),
      meanItlMs: num(r.mean_itl_ms),
    })
  }
  return out.sort((a, b) => a.concurrency - b.concurrency)
}

function extractKernels(rows: unknown): KernelPoint[] {
  if (!Array.isArray(rows)) return []
  const out: KernelPoint[] = []
  for (const item of rows) {
    const r = rec(item)
    const name = r ? str(r.name) : null
    const avgUs = r ? num(r.avg_us) : null
    if (!r || !name || avgUs === null) continue
    out.push({
      name,
      tier: str(r.tier) ?? 'unknown',
      avgUs,
      effectiveGbS: num(r.effective_gb_s),
    })
  }
  return out
}

function extractLayer0(rows: unknown): ProbeLayer0Point[] {
  if (!Array.isArray(rows)) return []
  const out: ProbeLayer0Point[] = []
  for (const item of rows) {
    const r = rec(item)
    const batchSize = r ? num(r.batch_size) : null
    const per = r ? num(r.projected_tps_per_stream) : null
    const agg = r ? num(r.projected_aggregate_tps) : null
    if (batchSize === null || per === null || agg === null) continue
    out.push({ batchSize, projectedPerStreamTps: per, projectedAggregateTps: agg })
  }
  return out.sort((a, b) => a.batchSize - b.batchSize)
}

function extractContextKv(d: Record<string, unknown>): string {
  const parts: string[] = []
  for (const key of ['context_length', 'max_context', 'kv_capacity', 'kv_cache_gib', 'precision']) {
    if (d[key] !== undefined && d[key] !== null) parts.push(`${key}=${String(d[key])}`)
  }
  return parts.length ? parts.join(', ') : 'not recorded in receipt'
}

export function parseReceipt(
  file: string,
  rawText: string,
  mtimeMs: number,
): { receipt: ReceiptSummary; baseline?: BaselineEntry } {
  let parsed: unknown
  try {
    parsed = JSON.parse(rawText)
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    return {
      receipt: {
        file,
        kind: 'malformed',
        status: 'error',
        label: `${file} (malformed JSON)`,
        timestampMs: mtimeMs,
        timestampText: new Date(mtimeMs).toISOString(),
        elapsedSeconds: null,
        gb300FreeGib: null,
        gb300TotalGib: null,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'unreadable JSON',
        contextKvValidation: 'not recorded',
        blockers: [`Malformed JSON: ${msg}`],
        parseError: msg,
      },
    }
  }

  const d = rec(parsed)
  if (!d) {
    return {
      receipt: {
        file,
        kind: 'malformed',
        status: 'error',
        label: `${file} (non-object JSON)`,
        timestampMs: mtimeMs,
        timestampText: new Date(mtimeMs).toISOString(),
        elapsedSeconds: null,
        gb300FreeGib: null,
        gb300TotalGib: null,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'unexpected JSON root',
        contextKvValidation: 'not recorded',
        blockers: ['Expected a JSON object at top level'],
        parseError: 'Top-level JSON value is not an object',
      },
    }
  }

  const ts = parseTimestamp(d, file, mtimeMs)
  const elapsedSeconds = num(d.elapsed_seconds)
  const gb300FreeGib = num(d.gb300_free_gib)
  const gb300TotalGib = num(d.gb300_total_gib)
  const contextKvValidation = extractContextKv(d)

  // 1. Historical baseline sweep (`baseline-*.json`)
  if (file.startsWith('baseline-') && Array.isArray(d.sweep)) {
    const sweep = extractSweep(d.sweep)
    const name = str(d.name) ?? file.replace(/\.json$/, '')
    const correctnessPrompts = Array.isArray(d.correctness) ? d.correctness.length : 0
    const baseline: BaselineEntry = {
      file,
      name,
      model: str(d.model),
      timestamp: ts.text,
      historical: true,
      note: HISTORICAL_BASELINE_NOTE,
      correctnessPrompts,
      sweep,
    }
    return {
      baseline,
      receipt: {
        file,
        kind: 'baseline',
        status: 'pass',
        label: `Historical baseline: ${name}`,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: sweep,
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: `${correctnessPrompts} historical prompt samples (not newly validated)`,
        contextKvValidation: 'historical baseline — not newly validated',
        blockers: [],
        parseError: null,
      },
    }
  }

  // 2. Agent benchmark (`terminal-bench@2.0`, etc.)
  if (str(d.benchmark)) {
    const benchmark = str(d.benchmark)!
    const task = str(d.task)
    const rawStatus = str(d.status) ?? 'unknown'
    const exception = str(d.exception)
    const validScore = d.valid_suite_score === true
    const exitCode = num(d.exit_code)
    const preflight = rec(d.preflight)
    const status: ReceiptStatus =
      rawStatus.includes('timeout') || rawStatus.includes('timed_out') || exception?.includes('Timeout')
        ? 'timeout'
        : validScore && exitCode === 0
          ? 'pass'
          : 'fail'
    const blockers: string[] = []
    if (status === 'timeout') blockers.push(`${benchmark}: ${rawStatus}${exception ? ` (${exception})` : ''}`)
    else if (status === 'fail') blockers.push(`${benchmark}: ${rawStatus} (exit ${exitCode ?? '?'})`)
    if (!validScore) blockers.push('No valid suite score (capped smoke test)')
    const pfStatus = preflight ? str(preflight.status) : null
    const qualitySummary = pfStatus
      ? `${rawStatus}; preflight ${pfStatus}; valid_suite_score=${String(validScore)}`
      : `${rawStatus}; valid_suite_score=${String(validScore)}`

    return {
      receipt: {
        file,
        kind: 'agent_eval',
        status,
        label: task ? `${benchmark} · ${task}` : benchmark,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary,
        contextKvValidation,
        blockers,
        parseError: null,
      },
    }
  }

  // 3. Setup or path verification (`worktree-setup`, `fixed-model-path`)
  if (str(d.kind) === 'worktree-setup' || str(d.scope) === 'fixed-model-path') {
    const label = str(d.kind) === 'worktree-setup' ? 'Worktree setup verification' : 'Fixed model-path verification (cpu/mock)'
    const passed = str(d.result) === 'pass' || num(d.exit_code) === 0
    const blockers: string[] = []
    const gap = str(d.measurement_gap)
    if (gap) blockers.push(gap)
    return {
      receipt: {
        file,
        kind: 'verification',
        status: passed ? 'pass' : 'fail',
        label,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'Setup/path check only — inference not measured',
        contextKvValidation: 'not measured (setup/path check)',
        blockers,
        parseError: null,
      },
    }
  }

  // 4. Failed cycle receipt (`*-failed.json` or explicit `failure` field)
  if (file.endsWith('-failed.json') || str(d.failure)) {
    const failure = str(d.failure) ?? 'Cycle failed'
    return {
      receipt: {
        file,
        kind: 'failed',
        status: 'fail',
        label: 'Failed cycle',
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'Not run (failed before benchmark)',
        contextKvValidation: 'not run',
        blockers: [failure],
        parseError: null,
      },
    }
  }

  // 5. `ds-bench` cycle (`Probe` / `Gb300` / `Full` / `Mock`) or real-model `sweep` cycle
  const mode = str(d.mode)
  const modeLower = mode?.toLowerCase() ?? ''
  if (mode || Array.isArray(d.sweep)) {
    const isFullModel =
      modeLower === 'gb300' || modeLower === 'full' || (Array.isArray(d.sweep) && modeLower !== 'probe' && modeLower !== 'mock')
    const kind: ReceiptKind = isFullModel ? 'full_model' : modeLower === 'mock' ? 'verification' : 'probe'
    const coh = rec(d.coherence)
    const coherence: 'passed' | 'failed' | 'not_run' = coh
      ? coh.passed === true
        ? 'passed'
        : 'failed'
      : 'not_run'
    const kernels = extractKernels(d.kernels)
    const probeLayer0 = isFullModel ? [] : extractLayer0(d.layer0_probe)
    const realModelSweep = isFullModel ? extractSweep(d.sweep ?? d.responses_api) : []
    const hasProbeApi = !isFullModel && Array.isArray(d.responses_api) && d.responses_api.length > 0
    const blockers: string[] = []
    if (d.timed_out === true) blockers.push('Hit 5-minute cycle cap (timed_out=true)')
    if (coherence === 'failed') blockers.push(`Coherence failed: ${str(coh?.error) ?? 'see detail'}`)
    const verification = rec(d.verification)
    const vNote = verification ? str(verification.note) : null
    if (vNote) blockers.push(vNote)

    const status: ReceiptStatus =
      d.timed_out === true ? 'timeout' : coherence === 'failed' ? 'fail' : 'pass'
    const qualitySummary =
      coherence === 'passed'
        ? 'Python coherence passed (ast + exec)'
        : coherence === 'failed'
          ? 'Python coherence failed'
          : isFullModel
            ? 'Coherence not recorded'
            : 'Probe only (coherence not run)'

    return {
      receipt: {
        file,
        kind,
        status,
        label: isFullModel
          ? `Full-model ${mode ?? 'sweep'}`
          : modeLower === 'mock'
            ? 'Mock cycle (not real-model)'
            : `SM103 Probe${hasProbeApi ? ' + mock API' : ''}`,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep,
        probeLayer0,
        kernels,
        hasProbeApi,
        coherence,
        qualitySummary,
        contextKvValidation,
        blockers,
        parseError: null,
      },
    }
  }

  // 6. Unknown valid JSON
  return {
    receipt: {
      file,
      kind: 'unknown',
      status: 'partial',
      label: file,
      timestampMs: ts.ms,
      timestampText: ts.text,
      elapsedSeconds,
      gb300FreeGib,
      gb300TotalGib,
      realModelSweep: [],
      probeLayer0: [],
      kernels: [],
      hasProbeApi: false,
      coherence: 'not_run',
      qualitySummary: 'Unrecognized receipt schema',
      contextKvValidation,
      blockers: [],
      parseError: null,
    },
  }
}

function classifyLatestMd(text: string, mtimeMs: number): LatestMd {
  const headingMatch = /^#\s+(.+)$/m.exec(text)
  const firstHeading = headingMatch ? headingMatch[1].trim() : null
  const lower = `${firstHeading ?? ''}\n${text.slice(0, 600)}`.toLowerCase()
  if (lower.includes('worktree setup')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Worktree setup verification (not speed)' }
  }
  if (lower.includes('terminal-bench')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Terminal-Bench smoke test (not throughput)' }
  }
  if (lower.includes('model path')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Model-path check (cpu/mock)' }
  }
  if (lower.includes('probe') || lower.includes('not measured')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Non-full-model / partial receipt' }
  }
  return { text, mtimeMs, firstHeading, isRealModelResult: true, kindHint: 'Latest cycle summary' }
}

export async function readResultsSummary(projectRoot: string): Promise<ResultsSummary> {
  const resultsDir = join(projectRoot, 'results')
  const counts: Record<ReceiptKind, number> = {
    full_model: 0,
    baseline: 0,
    probe: 0,
    agent_eval: 0,
    verification: 0,
    failed: 0,
    malformed: 0,
    unknown: 0,
  }
  const baselines: BaselineEntry[] = []
  const receipts: ReceiptSummary[] = []
  let latestMd: LatestMd | null = null

  let entries: string[]
  try {
    entries = await readdir(resultsDir)
  } catch {
    return {
      resultsDir,
      scannedAtMs: Date.now(),
      baselines,
      latestRealModel: null,
      latestAgentEval: null,
      latestProbe: null,
      receipts,
      counts,
      latestMd,
    }
  }

  const jsonFiles = entries.filter((f) => SAFE_JSON_FILE.test(f))
  await Promise.all(
    jsonFiles.map(async (file) => {
      const fullPath = join(resultsDir, file)
      try {
        const [raw, st] = await Promise.all([readFile(fullPath, 'utf8'), stat(fullPath)])
        const { receipt, baseline } = parseReceipt(file, raw, st.mtimeMs)
        receipts.push(receipt)
        if (baseline) baselines.push(baseline)
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        receipts.push({
          file,
          kind: 'malformed',
          status: 'error',
          label: `${file} (read error)`,
          timestampMs: null,
          timestampText: null,
          elapsedSeconds: null,
          gb300FreeGib: null,
          gb300TotalGib: null,
          realModelSweep: [],
          probeLayer0: [],
          kernels: [],
          hasProbeApi: false,
          coherence: 'not_run',
          qualitySummary: 'unreadable file',
          contextKvValidation: 'not recorded',
          blockers: [`Read error: ${msg}`],
          parseError: msg,
        })
      }
    }),
  )

  // Deterministic sort: newest timestamp first, then filename descending.
  receipts.sort((a, b) => (b.timestampMs ?? 0) - (a.timestampMs ?? 0) || b.file.localeCompare(a.file))
  baselines.sort((a, b) => a.file.localeCompare(b.file))
  for (const r of receipts) counts[r.kind]++

  if (entries.includes('latest.md')) {
    try {
      const mdPath = join(resultsDir, 'latest.md')
      const [text, st] = await Promise.all([readFile(mdPath, 'utf8'), stat(mdPath)])
      latestMd = classifyLatestMd(text, st.mtimeMs)
    } catch {
      latestMd = null
    }
  }

  return {
    resultsDir,
    scannedAtMs: Date.now(),
    baselines,
    latestRealModel: receipts.find((r) => r.kind === 'full_model' && r.realModelSweep.length > 0) ?? null,
    latestAgentEval: receipts.find((r) => r.kind === 'agent_eval') ?? null,
    latestProbe: receipts.find((r) => r.kind === 'probe') ?? null,
    receipts,
    counts,
    latestMd,
  }
}

export async function readReceiptDetail(projectRoot: string, file: unknown): Promise<ReceiptDetail> {
  if (typeof file !== 'string' || !SAFE_JSON_FILE.test(file)) {
    throw new Error('Expected a safe JSON filename in results/')
  }
  const fullPath = join(projectRoot, 'results', file)
  const buf = await readFile(fullPath)
  const truncated = buf.byteLength > MAX_DETAIL_BYTES
  const text = buf.subarray(0, MAX_DETAIL_BYTES).toString('utf8')
  if (truncated) {
    return { file, parseError: null, raw: text, truncated: true }
  }
  try {
    const parsed = JSON.parse(text)
    return { file, parseError: null, raw: JSON.stringify(parsed, null, 2), truncated: false }
  } catch (err) {
    return {
      file,
      parseError: err instanceof Error ? err.message : String(err),
      raw: text,
      truncated: false,
    }
  }
}
