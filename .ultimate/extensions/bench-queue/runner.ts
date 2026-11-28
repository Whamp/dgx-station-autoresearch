import { execFile as execFileCb, spawn } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import {
  closeSync,
  existsSync,
  fsyncSync,
  linkSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  statSync,
  unlinkSync,
  writeSync,
} from 'node:fs'
import { basename, join } from 'node:path'
import { promisify } from 'node:util'
import { cleanupRunnerResults } from './git-pin.ts'
import { captureProcIdentity, terminateOwnedProcessGroup } from './proc-guard.ts'
import {
  CUDA_DEVICE_MODALITY,
  CUDA_HOME,
  GB300_LOCK_PATH,
  GB300_UUID,
} from './types.shared.ts'
import type {
  BenchJob,
  BenchJobResult,
  GpuComputeApp,
  GpuPreflightSnapshot,
  ProcIdentity,
  SidecarProvenance,
} from './types.shared.ts'

const execFile = promisify(execFileCb)

const FLOCK_BIN = '/usr/bin/flock'
const MAX_LOG_BYTES = 8 * 1024 * 1024
const PREFLIGHT_TIMEOUT_MS = 10_000

export function sha256Buffer(data: Buffer): string {
  return createHash('sha256').update(data).digest('hex')
}

export function sha256FileIfExists(filePath: string): string | null {
  if (!existsSync(filePath)) return null
  return sha256Buffer(readFileSync(filePath))
}

export function parseNvidiaSmiMemoryCsv(stdout: string): {
  freeMib: number
  usedMib: number
  totalMib: number
} {
  const line = stdout
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.length > 0)
  if (!line) throw new Error('Empty nvidia-smi memory output')
  const parts = line.split(',').map((p) => p.trim())
  if (parts.length < 3) {
    throw new Error(`Unexpected nvidia-smi memory CSV: ${line}`)
  }
  const freeMib = Number(parts[0])
  const usedMib = Number(parts[1])
  const totalMib = Number(parts[2])
  if (!Number.isFinite(freeMib) || !Number.isFinite(usedMib) || !Number.isFinite(totalMib)) {
    throw new Error(`Non-numeric nvidia-smi memory CSV: ${line}`)
  }
  return { freeMib, usedMib, totalMib }
}

export function parseNvidiaSmiAppsCsv(stdout: string): GpuComputeApp[] {
  const apps: GpuComputeApp[] = []
  for (const rawLine of stdout.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line) continue
    if (line.toLowerCase().includes('no running processes found')) continue
    const parts = line.split(',').map((p) => p.trim())
    if (parts.length < 3) continue
    const pid = Number(parts[0])
    const processName = parts[1] ?? ''
    const usedMatch = (parts[2] ?? '').match(/\d+/)
    const usedMib = usedMatch ? Number(usedMatch[0]) : 0
    if (Number.isInteger(pid) && pid > 0) {
      apps.push({ pid, processName, usedMib })
    }
  }
  return apps
}

export async function runPassiveGpuPreflight(): Promise<GpuPreflightSnapshot> {
  const [memOut, appsOut, vllmState] = await Promise.all([
    execFile(
      'nvidia-smi',
      [
        `--id=${GB300_UUID}`,
        '--query-gpu=memory.free,memory.used,memory.total',
        '--format=csv,noheader,nounits',
      ],
      { timeout: PREFLIGHT_TIMEOUT_MS, maxBuffer: 256 * 1024 },
    ).then((r) => r.stdout),
    execFile(
      'nvidia-smi',
      [
        `--id=${GB300_UUID}`,
        '--query-compute-apps=pid,process_name,used_memory',
        '--format=csv,noheader',
      ],
      { timeout: PREFLIGHT_TIMEOUT_MS, maxBuffer: 256 * 1024 },
    ).then((r) => r.stdout),
    execFile('systemctl', ['is-active', 'vllm-current.service'], {
      timeout: PREFLIGHT_TIMEOUT_MS,
      maxBuffer: 64 * 1024,
    })
      .then((r) => r.stdout.trim() || 'active')
      .catch((err: unknown) => {
        const stdout = (err as { stdout?: string }).stdout
        return typeof stdout === 'string' && stdout.trim() ? stdout.trim() : 'inactive'
      }),
  ])

  const mem = parseNvidiaSmiMemoryCsv(memOut)
  const computeApps = parseNvidiaSmiAppsCsv(appsOut)
  return {
    checkedAt: Date.now(),
    freeMib: mem.freeMib,
    usedMib: mem.usedMib,
    totalMib: mem.totalMib,
    computeApps,
    vllmServiceState: vllmState,
  }
}

export function evaluatePreflight(
  snapshot: GpuPreflightSnapshot,
  hbmBoundGib: number,
): { ok: boolean; reason: string | null } {
  if (snapshot.computeApps.length > 0) {
    const desc = snapshot.computeApps
      .map((a) => `${a.processName}(pid=${a.pid},${a.usedMib}MiB)`)
      .join(', ')
    return {
      ok: false,
      reason: `GB300 occupied by compute app(s): ${desc} (vllm-current.service=${snapshot.vllmServiceState}); refusing to stop external processes`,
    }
  }
  const requiredMib = Math.ceil(hbmBoundGib * 1024)
  if (snapshot.freeMib < requiredMib) {
    return {
      ok: false,
      reason: `Insufficient GB300 free HBM: ${snapshot.freeMib} MiB free < ${requiredMib} MiB required (vllm-current.service=${snapshot.vllmServiceState})`,
    }
  }
  return { ok: true, reason: null }
}

export async function probeAdvisoryLock(lockPath: string = GB300_LOCK_PATH): Promise<boolean> {
  try {
    await execFile(FLOCK_BIN, ['-n', lockPath, 'true'], { timeout: 5_000 })
    return true
  } catch {
    return false
  }
}

/**
 * Atomically write `data` to `targetPath` without ever overwriting an existing file.
 * Uses a unique temp file in the same directory + POSIX `link(2)` (which fails with
 * EEXIST if `targetPath` already exists) + cleanup of the temp file.
 */
export function writeFileAtomicNoClobber(
  targetPath: string,
  data: Buffer,
): { written: boolean; existed: boolean } {
  if (existsSync(targetPath)) {
    return { written: false, existed: true }
  }
  const tmpPath = `${targetPath}.tmp.${process.pid}.${randomBytes(6).toString('hex')}`
  let fd: number | null = null
  try {
    fd = openSync(tmpPath, 'wx', 0o644)
    let offset = 0
    while (offset < data.length) {
      offset += writeSync(fd, data, offset, data.length - offset)
    }
    fsyncSync(fd)
    closeSync(fd)
    fd = null
    linkSync(tmpPath, targetPath)
    return { written: true, existed: false }
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'EEXIST') {
      return { written: false, existed: true }
    }
    throw err
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd)
      } catch {
        // ignore
      }
    }
    try {
      if (existsSync(tmpPath)) unlinkSync(tmpPath)
    } catch {
      // ignore
    }
  }
}

function findLatestCycleReceipt(runnerResultsDir: string): string | null {
  if (!existsSync(runnerResultsDir)) return null
  const candidates = readdirSync(runnerResultsDir)
    .filter((name) => name.startsWith('cycle-') && name.endsWith('.json'))
    .map((name) => {
      const fullPath = join(runnerResultsDir, name)
      const st = statSync(fullPath)
      return { name, fullPath, mtimeMs: st.mtimeMs }
    })
    .sort((a, b) => b.mtimeMs - a.mtimeMs || b.name.localeCompare(a.name))
  return candidates[0]?.fullPath ?? null
}

export type PublishedArtifacts = {
  receiptFile: string | null
  receiptSha256: string | null
  logFile: string
  logSha256: string
  sidecarFile: string
  binarySha256: string | null
  alreadyPublished: boolean
}

/**
 * Publish raw `cycle-*.json` receipt, job stdout/stderr log, and provenance sidecar
 * into canonical `<projectRoot>/results/` BEFORE any runner worktree cleanup.
 * Strictly byte-for-byte, idempotent, no-clobber, and never touches `results/latest.md`.
 */
export function publishJobArtifacts(params: {
  job: BenchJob
  runnerDir: string
  canonicalResultsDir: string
  logBuffer: Buffer
  exitCode: number | null
  exitSignal?: string | null
  timedOut: boolean
  durationMs: number
  binaryPath?: string
  now?: number
}): PublishedArtifacts {
  const {
    job,
    runnerDir,
    canonicalResultsDir,
    logBuffer,
    exitCode,
    exitSignal = null,
    timedOut,
    durationMs,
    binaryPath,
    now = Date.now(),
  } = params

  mkdirSync(canonicalResultsDir, { recursive: true })

  const sidecarName = `bench-queue-${job.id}.json`
  const sidecarPath = join(canonicalResultsDir, sidecarName)

  // Idempotent no-clobber: if this job's sidecar already exists in canonical results,
  // return its recorded metadata without modifying any host file.
  if (existsSync(sidecarPath)) {
    const existing = JSON.parse(readFileSync(sidecarPath, 'utf8')) as SidecarProvenance
    return {
      receiptFile: existing.receiptFile ?? null,
      receiptSha256: existing.receiptSha256 ?? null,
      logFile: existing.logFile ?? `bench-queue-${job.id}.log`,
      logSha256: existing.logSha256 ?? sha256Buffer(logBuffer),
      sidecarFile: sidecarName,
      binarySha256: existing.binarySha256 ?? null,
      alreadyPublished: true,
    }
  }

  // 1. Copy raw cycle-*.json receipt byte-for-byte unchanged, with collision-safe no-clobber naming.
  let receiptFile: string | null = null
  let receiptSha256: string | null = null
  const runnerResultsDir = join(runnerDir, 'results')
  const srcReceipt = findLatestCycleReceipt(runnerResultsDir)

  if (srcReceipt) {
    const rawBytes = readFileSync(srcReceipt)
    receiptSha256 = sha256Buffer(rawBytes)
    const originalName = basename(srcReceipt)
    const primaryTarget = join(canonicalResultsDir, originalName)
    const primaryWrite = writeFileAtomicNoClobber(primaryTarget, rawBytes)

    if (primaryWrite.written) {
      receiptFile = originalName
    } else {
      // Target filename already exists. Check if identical bytes; if different, use collision-safe suffix.
      const existingBytes = readFileSync(primaryTarget)
      if (existingBytes.equals(rawBytes)) {
        receiptFile = originalName
      } else {
        const stem = originalName.slice(0, -'.json'.length)
        const suffixedName = `${stem}-${job.id}.json`
        const suffixedTarget = join(canonicalResultsDir, suffixedName)
        writeFileAtomicNoClobber(suffixedTarget, rawBytes)
        receiptFile = suffixedName
      }
    }
  }

  // 2. Publish job stdout/stderr log (atomic no-clobber).
  const logFile = `bench-queue-${job.id}.log`
  const logPath = join(canonicalResultsDir, logFile)
  const logSha256 = sha256Buffer(logBuffer)
  writeFileAtomicNoClobber(logPath, logBuffer)

  // 3. Compute binary sha256 if built binary exists.
  const effectiveBinaryPath = binaryPath ?? join(runnerDir, 'target', 'release', 'ds-bench')
  const binarySha256 = sha256FileIfExists(effectiveBinaryPath)

  // 4. Write provenance sidecar (atomic no-clobber).
  // Authoritative outcome is strictly governed by outer process exit/signal/timeout,
  // never promoted to complete solely because the child wrote a cycle-*.json receipt.
  const authoritativeOutcome: 'complete' | 'failed' =
    !timedOut && exitCode === 0 && exitSignal === null ? 'complete' : 'failed'
  const sidecar: SidecarProvenance = {
    jobId: job.id,
    authoritativeOutcome,
    kind: job.kind,
    phase: job.phase,
    commit: job.commit,
    baseCommit: job.baseCommit,
    binarySha256,
    workload: job.workload,
    concurrencies: [...job.concurrencies],
    cacheState: job.cacheState,
    contextFloorTokens: job.contextFloorTokens,
    unmeasured: [...job.unmeasured],
    exitCode,
    exitSignal,
    timedOut,
    durationMs,
    receiptFile,
    receiptSha256,
    logFile,
    logSha256,
    publishedAt: now,
  }
  const sidecarBuf = Buffer.from(JSON.stringify(sidecar, null, 2) + '\n', 'utf8')
  writeFileAtomicNoClobber(sidecarPath, sidecarBuf)

  return {
    receiptFile,
    receiptSha256,
    logFile,
    logSha256,
    sidecarFile: sidecarName,
    binarySha256,
    alreadyPublished: false,
  }
}

export async function executeJobInRunner(params: {
  job: BenchJob
  runnerDir: string
  canonicalResultsDir: string
  lockPath?: string
  onProcStarted: (proc: ProcIdentity) => Promise<void>
  signal?: AbortSignal
}): Promise<BenchJobResult> {
  const {
    job,
    runnerDir,
    canonicalResultsDir,
    lockPath = GB300_LOCK_PATH,
    onProcStarted,
    signal,
  } = params

  // Clear stale runner results before running this job so only fresh receipts are picked up.
  cleanupRunnerResults(runnerDir)

  const useFlock = job.phase !== 'build'
  const spawnBin = useFlock ? FLOCK_BIN : job.command[0]!
  const spawnArgs = useFlock ? ['-n', lockPath, ...job.command] : job.command.slice(1)

  const startedAt = Date.now()
  const chunks: Buffer[] = []
  let capturedBytes = 0
  let logTruncated = false

  const appendChunk = (chunk: Buffer) => {
    if (capturedBytes >= MAX_LOG_BYTES) {
      logTruncated = true
      return
    }
    const remaining = MAX_LOG_BYTES - capturedBytes
    if (chunk.length <= remaining) {
      chunks.push(chunk)
      capturedBytes += chunk.length
    } else {
      chunks.push(chunk.subarray(0, remaining))
      capturedBytes += remaining
      logTruncated = true
    }
  }

  let timedOut = false
  let capturedIdentity: ProcIdentity | null = null

  const child = spawn(spawnBin, spawnArgs, {
    cwd: runnerDir,
    detached: true,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      CUDA_VISIBLE_DEVICES: GB300_UUID,
      CUDA_DEVICE_MODALITY: CUDA_DEVICE_MODALITY,
      CUDA_HOME: CUDA_HOME,
      MAX_CYCLE_SECONDS: String(job.expectedSeconds),
    },
  })

  if (child.pid !== undefined) {
    try {
      capturedIdentity = captureProcIdentity(child.pid, child.pid)
      await onProcStarted(capturedIdentity)
    } catch {
      // Child may have exited immediately (e.g. flock -n contention); handled on exit.
    }
  }

  child.stdout?.on('data', (d: Buffer) => appendChunk(d))
  child.stderr?.on('data', (d: Buffer) => appendChunk(d))

  const outerTimeoutMs = (job.expectedSeconds + 15) * 1000
  const timeoutHandle = setTimeout(() => {
    timedOut = true
    if (capturedIdentity) {
      void terminateOwnedProcessGroup(capturedIdentity)
    } else if (child.pid !== undefined) {
      try {
        process.kill(-child.pid, 'SIGTERM')
      } catch {
        // ignore
      }
    }
  }, outerTimeoutMs)

  const onAbort = () => {
    if (capturedIdentity) {
      void terminateOwnedProcessGroup(capturedIdentity)
    } else if (child.pid !== undefined) {
      try {
        process.kill(-child.pid, 'SIGTERM')
      } catch {
        // ignore
      }
    }
  }
  signal?.addEventListener('abort', onAbort, { once: true })

  const { exitCode, exitSignal } = await new Promise<{
    exitCode: number | null
    exitSignal: string | null
  }>((resolve) => {
    child.once('error', (err) => {
      appendChunk(Buffer.from(`\n[bench-queue] spawn error: ${err.message}\n`, 'utf8'))
      resolve({ exitCode: null, exitSignal: null })
    })
    child.once('close', (code, sig) => {
      resolve({ exitCode: code, exitSignal: sig })
    })
  })

  clearTimeout(timeoutHandle)
  signal?.removeEventListener('abort', onAbort)

  if (logTruncated) {
    chunks.push(Buffer.from('\n[bench-queue] log output truncated at 8 MiB\n', 'utf8'))
  }
  const logBuffer = Buffer.concat(chunks)
  const durationMs = Math.max(0, Date.now() - startedAt)

  // Publish raw receipt + log + provenance sidecar BEFORE cleaning runner results.
  const published = publishJobArtifacts({
    job,
    runnerDir,
    canonicalResultsDir,
    logBuffer,
    exitCode,
    exitSignal,
    timedOut,
    durationMs,
  })

  // Safe to clean runner worktree results only AFTER canonical publication succeeded.
  cleanupRunnerResults(runnerDir)

  const authoritativeOutcome: 'complete' | 'failed' =
    !timedOut && exitCode === 0 && exitSignal === null ? 'complete' : 'failed'

  return {
    authoritativeOutcome,
    exitCode,
    exitSignal,
    timedOut,
    durationMs,
    receiptFile: published.receiptFile,
    receiptSha256: published.receiptSha256,
    logFile: published.logFile,
    logSha256: published.logSha256,
    sidecarFile: published.sidecarFile,
    binarySha256: published.binarySha256,
    reason: timedOut
      ? 'timed_out'
      : authoritativeOutcome === 'complete'
        ? 'ok'
        : exitSignal !== null
          ? `signal_${exitSignal}`
          : `exit_code_${String(exitCode)}`,
  }
}
