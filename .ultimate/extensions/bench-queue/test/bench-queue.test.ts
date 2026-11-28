import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, it } from 'node:test'
import {
  parseProcStatStartTicks,
  terminateOwnedProcessGroup,
  verifyProcOwnership,
} from '../proc-guard.ts'
import {
  buildAllowlistedCommand,
  cancelJob,
  createInitialQueueState,
  markRunningJobsInterrupted,
  pauseQueue,
  resumeQueue,
  selectNextQueuedJob,
  submitJob,
  summarizeQueue,
} from '../queue.ts'
import {
  evaluatePreflight,
  executeJobInRunner,
  parseNvidiaSmiAppsCsv,
  parseNvidiaSmiMemoryCsv,
  publishJobArtifacts,
  sha256Buffer,
} from '../runner.ts'
import {
  INITIAL_PAUSE_REASON,
  MAX_QUEUED_PER_SUBMITTER,
  MAX_QUEUED_TOTAL,
  MIN_CONTEXT_FLOOR_TOKENS,
} from '../types.shared.ts'
import type { SidecarProvenance } from '../types.shared.ts'

const SHA_A = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
const SHA_B = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'

describe('bench-queue state transitions, priority, and caps', () => {
  it('starts paused by default and does not select jobs until resumed', () => {
    const state = createInitialQueueState()
    assert.equal(state.paused, true)
    assert.equal(state.pauseReason, INITIAL_PAUSE_REASON)

    const job = submitJob(state, {
      kind: 'kernel',
      commit: SHA_A,
      label: 'initial probe',
      submittedBy: 101,
    })
    assert.equal(job.status, 'queued')
    assert.equal(selectNextQueuedJob(state), null)

    resumeQueue(state)
    assert.equal(state.paused, false)
    assert.equal(state.pauseReason, null)
    assert.equal(selectNextQueuedJob(state)?.id, job.id)

    pauseQueue(state, 'manual hold')
    assert.equal(state.paused, true)
    assert.equal(state.pauseReason, 'manual hold')
    assert.equal(selectNextQueuedJob(state), null)
  })

  it('orders queued jobs by correctness > kernel > fullmodel > profile and FIFO within class', () => {
    const state = createInitialQueueState()
    resumeQueue(state)

    const p1 = submitJob(state, { kind: 'profile', commit: SHA_A, label: 'p1', submittedBy: 1 })
    const f1 = submitJob(state, { kind: 'fullmodel', commit: SHA_A, label: 'f1', submittedBy: 2 })
    const k1 = submitJob(state, { kind: 'kernel', commit: SHA_A, label: 'k1', submittedBy: 3 })
    const c1 = submitJob(state, { kind: 'correctness', commit: SHA_A, label: 'c1', submittedBy: 4 })
    const k2 = submitJob(state, { kind: 'kernel', commit: SHA_A, label: 'k2', submittedBy: 5 })
    const c2 = submitJob(state, { kind: 'correctness', commit: SHA_A, label: 'c2', submittedBy: 6 })

    const order: string[] = []
    while (true) {
      const next = selectNextQueuedJob(state)
      if (!next) break
      order.push(next.id)
      cancelJob(state, next.id)
    }

    assert.deepEqual(order, [c1.id, c2.id, k1.id, k2.id, f1.id, p1.id])
  })

  it('enforces backlog caps: max 12 queued total and max 2 per submitter', () => {
    const state = createInitialQueueState()

    submitJob(state, { kind: 'kernel', commit: SHA_A, label: 's1-1', submittedBy: 10 })
    submitJob(state, { kind: 'kernel', commit: SHA_A, label: 's1-2', submittedBy: 10 })
    assert.throws(
      () => submitJob(state, { kind: 'kernel', commit: SHA_A, label: 's1-3', submittedBy: 10 }),
      new RegExp(`already has ${MAX_QUEUED_PER_SUBMITTER} queued jobs`),
    )

    // Fill up to 12 total across 6 submitters (2 each).
    for (let submitter = 11; submitter <= 15; submitter++) {
      submitJob(state, { kind: 'kernel', commit: SHA_A, label: `s${submitter}-1`, submittedBy: submitter })
      submitJob(state, { kind: 'kernel', commit: SHA_A, label: `s${submitter}-2`, submittedBy: submitter })
    }
    assert.equal(summarizeQueue(state).queuedCount, MAX_QUEUED_TOTAL)

    assert.throws(
      () => submitJob(state, { kind: 'correctness', commit: SHA_A, label: 'overflow', submittedBy: 99 }),
      new RegExp(`maximum ${MAX_QUEUED_TOTAL} queued jobs`),
    )
  })

  it('cancels queued and running jobs cleanly and rejects double-cancel', () => {
    const state = createInitialQueueState()
    const job = submitJob(state, { kind: 'kernel', commit: SHA_A, label: 'cancel-me', submittedBy: 7 })
    const res = cancelJob(state, job.id, 1234)
    assert.equal(res.wasRunning, false)
    assert.equal(res.job.status, 'cancelled')
    assert.equal(res.job.result?.reason, 'cancelled')
    assert.throws(() => cancelJob(state, job.id), /already cancelled/)
  })
})

describe('bench-queue validation and allowlisted command templates', () => {
  it('validates commit SHAs, expectedSeconds, contextFloorTokens, and concurrencies', () => {
    const state = createInitialQueueState()

    // Invalid commit SHA
    assert.throws(
      () => submitJob(state, { kind: 'kernel', commit: 'not-a-sha', label: 'bad', submittedBy: 1 }),
      /40-character hexadecimal/,
    )
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'kernel',
          commit: SHA_A,
          baseCommit: '1234567',
          label: 'bad-base',
          submittedBy: 1,
        }),
      /baseCommit must be a 40-character hexadecimal/,
    )

    // Invalid expectedSeconds
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'kernel',
          commit: SHA_A,
          label: 'too-short',
          submittedBy: 1,
          expectedSeconds: 0,
        }),
      /expectedSeconds must be an integer between 1 and 300/,
    )
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'kernel',
          commit: SHA_A,
          label: 'too-long',
          submittedBy: 1,
          expectedSeconds: 301,
        }),
      /expectedSeconds must be an integer between 1 and 300/,
    )

    // Invalid contextFloorTokens
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'fullmodel',
          commit: SHA_A,
          label: 'low-ctx',
          submittedBy: 1,
          contextFloorTokens: MIN_CONTEXT_FLOOR_TOKENS - 1,
        }),
      /contextFloorTokens must be an integer >= 500000/,
    )

    // Invalid concurrencies
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'fullmodel',
          commit: SHA_A,
          label: 'bad-conc',
          submittedBy: 1,
          concurrencies: [1, 2, 4],
        }),
      /Invalid concurrency 2/,
    )

    // Valid submission with deduped/sorted concurrencies and contextFloorTokens >= 500_000
    const ok = submitJob(state, {
      kind: 'fullmodel',
      commit: SHA_A.toUpperCase(),
      baseCommit: SHA_B,
      label: 'valid; rm -rf / && $(whoami)',
      submittedBy: 2,
      expectedSeconds: 240,
      concurrencies: [8, 1, 4, 1],
      contextFloorTokens: 500_000,
    })
    assert.equal(ok.commit, SHA_A)
    assert.equal(ok.baseCommit, SHA_B)
    assert.deepEqual(ok.concurrencies, [1, 4, 8])
    assert.equal(ok.contextFloorTokens, 500_000)
    // User label never enters command argv (no shell injection possible).
    assert.equal(ok.command.some((arg) => arg.includes('rm -rf') || arg.includes('whoami')), false)
  })

  it('builds exact allowlisted command templates across kinds and phases', () => {
    assert.deepEqual(
      buildAllowlistedCommand({
        kind: 'fullmodel',
        phase: 'build',
        workload: 'fullmodel_sweep',
        expectedSeconds: 300,
        concurrencies: [1, 4],
        maxOutputTokens: 64,
      }),
      ['./scripts/run_test_cycle.sh', '--command', 'cargo', 'build', '--release', '--workspace'],
    )

    assert.deepEqual(
      buildAllowlistedCommand({
        kind: 'correctness',
        phase: 'combined',
        workload: 'coherence_only',
        expectedSeconds: 300,
        concurrencies: [],
        maxOutputTokens: 32,
      }),
      ['./scripts/run_test_cycle.sh', 'gb300', '--coherence-only', '--max-output-tokens', '32'],
    )

    assert.deepEqual(
      buildAllowlistedCommand({
        kind: 'correctness',
        phase: 'eval',
        workload: 'fullmodel_correctness',
        expectedSeconds: 200,
        concurrencies: [1],
        maxOutputTokens: 64,
      }),
      [
        './scripts/run_test_cycle.sh',
        '--command',
        './target/release/ds-bench',
        '--mode',
        'gb300',
        '--concurrencies',
        '1',
        '--max-output-tokens',
        '64',
        '--max-seconds',
        '185',
        '--results-dir',
        'results',
      ],
    )

    assert.deepEqual(
      buildAllowlistedCommand({
        kind: 'kernel',
        phase: 'combined',
        workload: 'gpu_only',
        expectedSeconds: 120,
        concurrencies: [],
        maxOutputTokens: 64,
      }),
      ['./scripts/run_test_cycle.sh', 'probe', '--gpu-only'],
    )

    assert.deepEqual(
      buildAllowlistedCommand({
        kind: 'profile',
        phase: 'combined',
        workload: 'ncu_probe',
        expectedSeconds: 180,
        concurrencies: [],
        maxOutputTokens: 64,
      }),
      [
        './scripts/run_test_cycle.sh',
        '--command',
        '/usr/local/cuda-13.2/bin/ncu',
        '--set',
        'basic',
        '--target-processes',
        'all',
        './target/release/ds-bench',
        '--mode',
        'probe',
        '--gpu-only',
        '--max-seconds',
        '165',
        '--results-dir',
        'results',
      ],
    )
  })
})

describe('proc-guard PID ownership and crash recovery', () => {
  function makeStatLine(pid: number, comm: string, startTicks: number): string {
    // Field 3 (state) is index 0 after ')', field 22 (starttime) is index 19.
    const trailing = new Array<string>(25).fill('0')
    trailing[0] = 'S'
    trailing[19] = String(startTicks)
    return `${pid} (${comm}) ${trailing.join(' ')}`
  }

  it('parses starttime from /proc/<pid>/stat even when comm has spaces and parentheses', () => {
    const stat = makeStatLine(4242, 'ds-bench (gpu worker) v1', 987654321)
    assert.equal(parseProcStatStartTicks(stat), 987654321)
  })

  it('verifies ownership via boot_id + start_ticks and refuses to kill reused PIDs', async () => {
    const fakeProc = mkdtempSync(join(tmpdir(), 'bq-proc-'))
    try {
      mkdirSync(join(fakeProc, 'sys/kernel/random'), { recursive: true })
      mkdirSync(join(fakeProc, '4242'), { recursive: true })
      writeFileSync(join(fakeProc, 'sys/kernel/random/boot_id'), 'boot-uuid-1\n')
      writeFileSync(join(fakeProc, '4242/stat'), makeStatLine(4242, 'ds-bench', 55555))

      const ownedId = { bootId: 'boot-uuid-1', pid: 4242, pgid: 4242, startTicks: 55555 }
      const checkOwned = verifyProcOwnership(ownedId, fakeProc)
      assert.equal(checkOwned.alive, true)
      assert.equal(checkOwned.owned, true)
      assert.equal(checkOwned.uncertain, false)

      // Different start_ticks => PID was reused, must NOT signal.
      const reusedId = { bootId: 'boot-uuid-1', pid: 4242, pgid: 4242, startTicks: 11111 }
      const signals: { pid: number; signal: string }[] = []
      const termReused = await terminateOwnedProcessGroup(reusedId, {
        procRoot: fakeProc,
        killFn: (pid, signal) => {
          signals.push({ pid, signal })
        },
        graceMs: 20,
        pollMs: 5,
      })
      assert.equal(termReused.terminated, false)
      assert.equal(termReused.uncertain, false)
      assert.equal(termReused.reason, 'pid_reused')
      assert.equal(signals.length, 0)

      // Different boot_id => host rebooted, must NOT signal.
      const rebootedId = { bootId: 'boot-uuid-old', pid: 4242, pgid: 4242, startTicks: 55555 }
      const checkReboot = verifyProcOwnership(rebootedId, fakeProc)
      assert.equal(checkReboot.alive, false)
      assert.equal(checkReboot.reason, 'boot_id_changed')

      // Verified owner => sends SIGTERM to -pgid and observes exit when proc disappears.
      const termOwned = await terminateOwnedProcessGroup(ownedId, {
        procRoot: fakeProc,
        killFn: (pid, signal) => {
          signals.push({ pid, signal })
          if (signal === 'SIGTERM') {
            rmSync(join(fakeProc, '4242/stat'), { force: true })
          }
        },
        graceMs: 100,
        pollMs: 10,
      })
      assert.equal(termOwned.terminated, true)
      assert.equal(termOwned.uncertain, false)
      assert.deepEqual(signals, [{ pid: -4242, signal: 'SIGTERM' }])
    } finally {
      rmSync(fakeProc, { recursive: true, force: true })
    }
  })

  it('marks running jobs failed (interrupted_by_restart) without retry and pauses on uncertain cleanup', () => {
    const state = createInitialQueueState()
    resumeQueue(state)
    const job = submitJob(state, { kind: 'kernel', commit: SHA_A, label: 'in-flight', submittedBy: 5 })
    const live = state.jobs.find((j) => j.id === job.id)!
    live.status = 'running'
    live.startedAt = 1000
    live.proc = { bootId: 'b1', pid: 999, pgid: 999, startTicks: 123 }

    const details = new Map([[job.id, { uncertain: true, reason: 'sigterm_failed: EPERM' }]])
    const interrupted = markRunningJobsInterrupted(state, 2000, details)

    assert.equal(interrupted.length, 1)
    assert.equal(live.status, 'failed')
    assert.equal(live.proc, null)
    assert.equal(live.result?.reason, 'interrupted_by_restart')
    assert.equal(state.paused, true)
    assert.match(state.pauseReason ?? '', /uncertain cleanup/)
    // Never silently retried
    assert.equal(selectNextQueuedJob(state), null)
  })
})

describe('passive preflight parsers and canonical artifact publication', () => {
  it('parses nvidia-smi memory/apps CSV and blocks when occupied or low HBM', () => {
    const mem = parseNvidiaSmiMemoryCsv('240000, 16703, 256703\n')
    assert.deepEqual(mem, { freeMib: 240000, usedMib: 16703, totalMib: 256703 })

    const noApps = parseNvidiaSmiAppsCsv('')
    assert.deepEqual(noApps, [])

    const apps = parseNvidiaSmiAppsCsv('1234, /usr/bin/vllm, 210000 MiB\n')
    assert.deepEqual(apps, [{ pid: 1234, processName: '/usr/bin/vllm', usedMib: 210000 }])

    const occupiedCheck = evaluatePreflight(
      { checkedAt: 1, ...mem, computeApps: apps, vllmServiceState: 'active' },
      2,
    )
    assert.equal(occupiedCheck.ok, false)
    assert.match(occupiedCheck.reason ?? '', /occupied by compute app/)

    const lowHbmCheck = evaluatePreflight(
      { checkedAt: 1, freeMib: 10000, usedMib: 246703, totalMib: 256703, computeApps: [], vllmServiceState: 'inactive' },
      220,
    )
    assert.equal(lowHbmCheck.ok, false)
    assert.match(lowHbmCheck.reason ?? '', /Insufficient GB300 free HBM/)
  })

  it('publishes raw receipt + log + sidecar before runner worktree deletion, preserves latest.md, and is idempotent/no-clobber', () => {
    const sandbox = mkdtempSync(join(tmpdir(), 'bq-publish-'))
    const runnerDir = join(sandbox, 'bench-runner')
    const canonicalResultsDir = join(sandbox, 'canonical-results')

    try {
      mkdirSync(join(runnerDir, 'results'), { recursive: true })
      mkdirSync(canonicalResultsDir, { recursive: true })

      // Existing host results/latest.md must remain completely untouched.
      const latestMdPath = join(canonicalResultsDir, 'latest.md')
      const originalLatestMd = '# Existing Host Latest\nDo not overwrite me.\n'
      writeFileSync(latestMdPath, originalLatestMd, 'utf8')

      // Write raw cycle receipt into temp runner worktree.
      const receiptName = 'cycle-20261128-120000.json'
      const rawReceiptBytes = Buffer.from(
        '{"mode":"probe","single_stream_tps":123.45,"raw_preserve":true}\n',
        'utf8',
      )
      writeFileSync(join(runnerDir, 'results', receiptName), rawReceiptBytes)

      const logBuffer = Buffer.from('[bench-queue] stdout line 1\n[bench-queue] done\n', 'utf8')
      const expectedReceiptSha = sha256Buffer(rawReceiptBytes)
      const expectedLogSha = sha256Buffer(logBuffer)

      const state = createInitialQueueState()
      const job = submitJob(state, {
        kind: 'kernel',
        phase: 'eval',
        commit: SHA_A,
        baseCommit: SHA_B,
        label: 'publish-persistence-test',
        submittedBy: 42,
        contextFloorTokens: 524_288,
        cacheState: 'warm',
        unmeasured: ['fullmodel_c8'],
      })

      const pub1 = publishJobArtifacts({
        job,
        runnerDir,
        canonicalResultsDir,
        logBuffer,
        exitCode: 0,
        timedOut: false,
        durationMs: 4200,
        now: 1700000000000,
      })

      assert.equal(pub1.alreadyPublished, false)
      assert.equal(pub1.receiptFile, receiptName)
      assert.equal(pub1.receiptSha256, expectedReceiptSha)
      assert.equal(pub1.logFile, `bench-queue-${job.id}.log`)
      assert.equal(pub1.logSha256, expectedLogSha)
      assert.equal(pub1.sidecarFile, `bench-queue-${job.id}.json`)

      // Delete the temp runner worktree completely to prove zero receipt/log loss.
      rmSync(runnerDir, { recursive: true, force: true })
      assert.equal(existsSync(runnerDir), false)

      // Verify canonical results still contain exact byte-for-byte receipt, log, and sidecar.
      const canonicalReceiptBytes = readFileSync(join(canonicalResultsDir, receiptName))
      assert.equal(canonicalReceiptBytes.equals(rawReceiptBytes), true)
      assert.equal(sha256Buffer(canonicalReceiptBytes), expectedReceiptSha)

      const canonicalLogBytes = readFileSync(join(canonicalResultsDir, `bench-queue-${job.id}.log`))
      assert.equal(canonicalLogBytes.equals(logBuffer), true)
      assert.equal(sha256Buffer(canonicalLogBytes), expectedLogSha)

      const sidecar = JSON.parse(
        readFileSync(join(canonicalResultsDir, `bench-queue-${job.id}.json`), 'utf8'),
      ) as SidecarProvenance
      assert.equal(sidecar.jobId, job.id)
      assert.equal(sidecar.commit, SHA_A)
      assert.equal(sidecar.baseCommit, SHA_B)
      assert.equal(sidecar.receiptFile, receiptName)
      assert.equal(sidecar.receiptSha256, expectedReceiptSha)
      assert.equal(sidecar.logFile, `bench-queue-${job.id}.log`)
      assert.equal(sidecar.logSha256, expectedLogSha)
      assert.equal(sidecar.contextFloorTokens, 524_288)
      assert.equal(sidecar.cacheState, 'warm')
      assert.deepEqual(sidecar.unmeasured, ['fullmodel_c8'])

      // Verify existing results/latest.md is untouched.
      assert.equal(readFileSync(latestMdPath, 'utf8'), originalLatestMd)

      // Re-running publication for the same jobId is idempotent & no-clobber.
      const pub2 = publishJobArtifacts({
        job,
        runnerDir,
        canonicalResultsDir,
        logBuffer: Buffer.from('DIFFERENT LOG THAT MUST NOT OVERWRITE', 'utf8'),
        exitCode: 1,
        timedOut: true,
        durationMs: 9999,
      })
      assert.equal(pub2.alreadyPublished, true)
      assert.equal(pub2.receiptSha256, expectedReceiptSha)
      assert.equal(pub2.logSha256, expectedLogSha)
      assert.equal(
        readFileSync(join(canonicalResultsDir, `bench-queue-${job.id}.log`)).equals(logBuffer),
        true,
      )

      // A second job producing the exact same cycle filename with different bytes must NOT clobber.
      const runnerDir2 = join(sandbox, 'bench-runner-2')
      mkdirSync(join(runnerDir2, 'results'), { recursive: true })
      const collidingBytes = Buffer.from('{"mode":"probe","single_stream_tps":999.99}\n', 'utf8')
      writeFileSync(join(runnerDir2, 'results', receiptName), collidingBytes)

      const job2 = submitJob(state, {
        kind: 'kernel',
        phase: 'eval',
        commit: SHA_B,
        label: 'colliding-filename-test',
        submittedBy: 42,
      })
      const pub3 = publishJobArtifacts({
        job: job2,
        runnerDir: runnerDir2,
        canonicalResultsDir,
        logBuffer: Buffer.from('job2 log\n', 'utf8'),
        exitCode: 0,
        timedOut: false,
        durationMs: 1000,
      })

      assert.equal(pub3.receiptFile, `cycle-20261128-120000-${job2.id}.json`)
      // Original file untouched!
      assert.equal(readFileSync(join(canonicalResultsDir, receiptName)).equals(rawReceiptBytes), true)
      // Suffixed file contains exact collidingBytes!
      assert.equal(
        readFileSync(join(canonicalResultsDir, pub3.receiptFile!)).equals(collidingBytes),
        true,
      )
      assert.equal(readFileSync(latestMdPath, 'utf8'), originalLatestMd)
    } finally {
      rmSync(sandbox, { recursive: true, force: true })
    }
  })

  it('marks outer exit 139 (SIGSEGV after receipt) as failed while preserving raw receipt and authoritative sidecar', async () => {
    const sandbox = mkdtempSync(join(tmpdir(), 'bench-queue-exit139-'))
    const runnerDir = join(sandbox, 'bench-runner')
    const canonicalResultsDir = join(sandbox, 'canonical-results')
    const lockPath = join(sandbox, 'test-gb300.lock')
    mkdirSync(join(runnerDir, 'results'), { recursive: true })
    mkdirSync(canonicalResultsDir, { recursive: true })

    try {
      const receiptName = 'cycle-1795883079.json'
      const rawReceipt =
        JSON.stringify({
          mode: 'probe',
          single_stream_tps: 80.8,
          note: 'child wrote receipt before teardown SIGSEGV',
        }) + '\n'
      const expectedReceiptSha = sha256Buffer(Buffer.from(rawReceipt, 'utf8'))

      // Simulate ds-bench writing a valid cycle-*.json receipt and then crashing with exit 139 on teardown.
      const fakeScript = [
        'const fs = require("node:fs");',
        `fs.writeFileSync(${JSON.stringify(join('results', receiptName))}, ${JSON.stringify(rawReceipt)});`,
        'console.log("wrote receipt before teardown crash");',
        'process.exit(139);',
      ].join(' ')

      const state = createInitialQueueState()
      const job = submitJob(state, {
        kind: 'kernel',
        phase: 'eval',
        commit: SHA_A,
        baseCommit: SHA_B,
        label: 'regression-exit-139-after-receipt',
        submittedBy: 4203,
        expectedSeconds: 30,
      })
      // Override command in unit test only to run CPU-only node script (no GPU allocation).
      job.command = [process.execPath, '-e', fakeScript]

      let observedProc = false
      const result = await executeJobInRunner({
        job,
        runnerDir,
        canonicalResultsDir,
        lockPath,
        onProcStarted: async () => {
          observedProc = true
        },
      })

      assert.equal(observedProc, true)
      assert.equal(result.exitCode, 139)
      assert.equal(result.authoritativeOutcome, 'failed')
      assert.equal(result.reason, 'exit_code_139')
      assert.equal(result.receiptFile, receiptName)
      assert.equal(result.receiptSha256, expectedReceiptSha)

      // Raw receipt preserved byte-for-byte unchanged in canonical results, even though runner results were cleaned.
      assert.equal(existsSync(join(runnerDir, 'results', receiptName)), false)
      assert.equal(readFileSync(join(canonicalResultsDir, receiptName), 'utf8'), rawReceipt)

      // Authoritative sidecar explicitly records failed outcome + exitCode 139.
      const sidecar = JSON.parse(
        readFileSync(join(canonicalResultsDir, `bench-queue-${job.id}.json`), 'utf8'),
      ) as SidecarProvenance
      assert.equal(sidecar.authoritativeOutcome, 'failed')
      assert.equal(sidecar.exitCode, 139)
      assert.equal(sidecar.exitSignal, null)
      assert.equal(sidecar.receiptFile, receiptName)
      assert.equal(sidecar.receiptSha256, expectedReceiptSha)
    } finally {
      rmSync(sandbox, { recursive: true, force: true })
    }
  })
})
