import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, it } from 'node:test'
import {
  pinCommit,
  quarantineRunnerResults,
  unpinCommit,
  verifyCycleProtocol,
} from '../git-pin.ts'
import {
  BENCH_QUEUE_JOB_ID_ENV,
  findJobTaggedPids,
  parseProcStatStartTicks,
  recoverRunningJobProcess,
  terminateJobProcesses,
  terminateOwnedProcessGroup,
  verifyProcOwnership,
} from '../proc-guard.ts'
import {
  buildAllowlistedCommand,
  cancelJob,
  createInitialQueueState,
  markJobQueued,
  markRunningJobsInterrupted,
  pauseQueue,
  reconcileSubmittingJobs,
  resumeQueue,
  selectNextQueuedJob,
  submitJob,
  summarizeQueue,
} from '../queue.ts'
import {
  checkMatchingBuild,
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
import type { BenchJobSubmitInput, BenchQueueState, SidecarProvenance } from '../types.shared.ts'

const SHA_A = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
const SHA_B = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'

function enqueueJob(state: BenchQueueState, input: BenchJobSubmitInput, now?: number) {
  const submitting = submitJob(state, input, now)
  return markJobQueued(state, submitting.id)
}

describe('bench-queue state transitions, priority, and caps', () => {
  it('starts paused by default and does not select jobs until resumed', () => {
    const state = createInitialQueueState()
    assert.equal(state.paused, true)
    assert.equal(state.pauseReason, INITIAL_PAUSE_REASON)
    assert.equal(state.lastBuilt, null)

    const submitting = submitJob(state, {
      kind: 'kernel',
      commit: SHA_A,
      label: 'initial probe',
      submittedBy: 101,
    })
    assert.equal(submitting.status, 'submitting')
    assert.match(submitting.id, /^bq-1-[0-9a-f]{8}$/)

    // A submitting job must NEVER be selected even when resumed.
    resumeQueue(state)
    assert.equal(selectNextQueuedJob(state), null)

    const job = markJobQueued(state, submitting.id)
    assert.equal(job.status, 'queued')
    assert.equal(selectNextQueuedJob(state)?.id, job.id)

    pauseQueue(state, 'manual hold')
    assert.equal(state.paused, true)
    assert.equal(state.pauseReason, 'manual hold')
    assert.equal(selectNextQueuedJob(state), null)
  })

  it('orders queued jobs by correctness > kernel > fullmodel > profile and FIFO within class', () => {
    const state = createInitialQueueState()
    resumeQueue(state)

    const p1 = enqueueJob(state, { kind: 'profile', phase: 'eval', commit: SHA_A, label: 'p1', submittedBy: 1 })
    const f1 = enqueueJob(state, { kind: 'fullmodel', commit: SHA_A, label: 'f1', submittedBy: 2 })
    const k1 = enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 'k1', submittedBy: 3 })
    const c1 = enqueueJob(state, { kind: 'correctness', commit: SHA_A, label: 'c1', submittedBy: 4 })
    const k2 = enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 'k2', submittedBy: 5 })
    const c2 = enqueueJob(state, { kind: 'correctness', commit: SHA_A, label: 'c2', submittedBy: 6 })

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

    enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 's1-1', submittedBy: 10 })
    enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 's1-2', submittedBy: 10 })
    assert.throws(
      () => enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 's1-3', submittedBy: 10 }),
      new RegExp(`already has ${MAX_QUEUED_PER_SUBMITTER} queued jobs`),
    )

    // Fill up to 12 total across 6 submitters (2 each).
    for (let submitter = 11; submitter <= 15; submitter++) {
      enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: `s${submitter}-1`, submittedBy: submitter })
      enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: `s${submitter}-2`, submittedBy: submitter })
    }
    assert.equal(summarizeQueue(state).queuedCount, MAX_QUEUED_TOTAL)

    assert.throws(
      () => enqueueJob(state, { kind: 'correctness', commit: SHA_A, label: 'overflow', submittedBy: 99 }),
      new RegExp(`maximum ${MAX_QUEUED_TOTAL} queued jobs`),
    )
  })

  it('cancels queued jobs immediately, marks running jobs cancelRequested without premature terminal transition, and rejects double-cancel', () => {
    const state = createInitialQueueState()
    const job = enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 'cancel-me', submittedBy: 7 })
    const res = cancelJob(state, job.id, 1234)
    assert.equal(res.wasRunning, false)
    assert.equal(res.job.status, 'cancelled')
    assert.equal(res.job.result?.reason, 'cancelled')
    assert.throws(() => cancelJob(state, job.id), /already cancelled/)

    const runningJob = enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 'running-cancel', submittedBy: 8 })
    const live = state.jobs.find((j) => j.id === runningJob.id)!
    live.status = 'running'
    live.startedAt = 5000

    const runCancel = cancelJob(state, runningJob.id, 6000)
    assert.equal(runCancel.wasRunning, true)
    assert.equal(runCancel.job.status, 'running')
    assert.equal(runCancel.job.cancelRequested, true)
    assert.equal(live.status, 'running')
    assert.equal(live.finishedAt, null)
  })

  it('reconciles stuck submitting jobs on startup as incomplete_submission', () => {
    const state = createInitialQueueState()
    const stuck = submitJob(state, { kind: 'kernel', commit: SHA_A, label: 'stuck-pin', submittedBy: 9 })
    assert.equal(stuck.status, 'submitting')

    const reconciled = reconcileSubmittingJobs(state, 9999)
    assert.equal(reconciled.length, 1)
    assert.equal(reconciled[0]?.id, stuck.id)
    assert.equal(reconciled[0]?.status, 'failed')
    assert.equal(reconciled[0]?.result?.reason, 'incomplete_submission')
  })
})

describe('bench-queue validation, HBM floor, lastBuilt, and allowlisted command templates', () => {
  it('validates commit SHAs, expectedSeconds, contextFloorTokens, concurrencies, profile/combined, and hbmBoundGib floor', () => {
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

    // Reject profile with phase: 'combined' (explicit or omitted default)
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'profile',
          phase: 'combined',
          commit: SHA_A,
          label: 'profile-combined',
          submittedBy: 1,
        }),
      /kind 'profile' cannot use phase 'combined'/,
    )
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'profile',
          commit: SHA_A,
          label: 'profile-default',
          submittedBy: 1,
        }),
      /kind 'profile' cannot use phase 'combined'/,
    )

    // Reject lowering hbmBoundGib below built-in floor (e.g. 0 for fullmodel or 1 for kernel)
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'fullmodel',
          commit: SHA_A,
          label: 'bypass-hbm-floor',
          submittedBy: 1,
          hbmBoundGib: 0,
        }),
      /cannot be below the minimum 220 GiB/,
    )
    assert.throws(
      () =>
        submitJob(state, {
          kind: 'kernel',
          phase: 'eval',
          commit: SHA_A,
          label: 'bypass-kernel-hbm-floor',
          submittedBy: 1,
          hbmBoundGib: 1,
        }),
      /cannot be below the minimum 2 GiB/,
    )

    // Build phase allows hbmBoundGib: 0
    const buildOk = submitJob(state, {
      kind: 'fullmodel',
      phase: 'build',
      commit: SHA_A,
      label: 'build-zero-hbm',
      submittedBy: 3,
      hbmBoundGib: 0,
    })
    assert.equal(buildOk.hbmBoundGib, 0)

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

  it('enforces lastBuilt commit and binary digest matching before eval', () => {
    const sandbox = mkdtempSync(join(tmpdir(), 'bq-lastbuilt-'))
    try {
      const binDir = join(sandbox, 'target', 'release')
      mkdirSync(binDir, { recursive: true })
      const binPath = join(binDir, 'ds-bench')
      const binBytes = Buffer.from('fake-ds-bench-binary-v1', 'utf8')
      writeFileSync(binPath, binBytes)
      const binSha = sha256Buffer(binBytes)

      // No lastBuilt recorded -> fail fast
      const noBuild = checkMatchingBuild(null, SHA_A, sandbox)
      assert.equal(noBuild.ok, false)
      if (!noBuild.ok) assert.equal(noBuild.reason, 'missing_matching_build')

      // Commit mismatch -> fail fast
      const wrongCommit = checkMatchingBuild(
        { commit: SHA_B, binarySha256: binSha, builtAt: 100 },
        SHA_A,
        sandbox,
      )
      assert.equal(wrongCommit.ok, false)
      if (!wrongCommit.ok) assert.equal(wrongCommit.reason, 'missing_matching_build')

      // Binary digest mismatch -> fail fast
      const wrongDigest = checkMatchingBuild(
        { commit: SHA_A, binarySha256: '0'.repeat(64), builtAt: 100 },
        SHA_A,
        sandbox,
      )
      assert.equal(wrongDigest.ok, false)
      if (!wrongDigest.ok) assert.equal(wrongDigest.reason, 'missing_matching_build')

      // Exact match -> ok
      const match = checkMatchingBuild(
        { commit: SHA_A, binarySha256: binSha, builtAt: 100 },
        SHA_A,
        sandbox,
      )
      assert.equal(match.ok, true)
      if (match.ok) assert.equal(match.binarySha256, binSha)
    } finally {
      rmSync(sandbox, { recursive: true, force: true })
    }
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
        phase: 'eval',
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

describe('proc-guard PID ownership, BENCH_QUEUE_JOB_ID tree scan, and crash recovery', () => {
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

  it('scans /proc for BENCH_QUEUE_JOB_ID grandchildren, kills full tree, and reports uncertain if any tagged PID survives', async () => {
    const fakeProc = mkdtempSync(join(tmpdir(), 'bq-tree-'))
    try {
      mkdirSync(join(fakeProc, 'sys/kernel/random'), { recursive: true })
      writeFileSync(join(fakeProc, 'sys/kernel/random/boot_id'), 'boot-uuid-2\n')

      // Leader 5000 (exited or different pgid) + grandchild 5001 in separate process group carrying BENCH_QUEUE_JOB_ID.
      mkdirSync(join(fakeProc, '5001'), { recursive: true })
      writeFileSync(
        join(fakeProc, '5001/environ'),
        `PATH=/usr/bin\0${BENCH_QUEUE_JOB_ID_ENV}=bq-7-deadbeef\0HOME=/tmp\0`,
      )
      // Unrelated process 5002 carrying different job id must NOT be touched.
      mkdirSync(join(fakeProc, '5002'), { recursive: true })
      writeFileSync(
        join(fakeProc, '5002/environ'),
        `PATH=/usr/bin\0${BENCH_QUEUE_JOB_ID_ENV}=bq-8-cafebabe\0`,
      )

      const scan = findJobTaggedPids('bq-7-deadbeef', { procRoot: fakeProc, selfPid: 999999 })
      assert.equal(scan.uncertain, false)
      assert.deepEqual(scan.pids, [5001])

      // Case 1: grandchild ignores SIGTERM, exits on SIGKILL -> terminated: true, uncertain: false.
      const sent1: { pid: number; signal: string }[] = []
      const res1 = await terminateJobProcesses(null, 'bq-7-deadbeef', {
        procRoot: fakeProc,
        selfPid: 999999,
        graceMs: 25,
        pollMs: 5,
        killFn: (pid, signal) => {
          sent1.push({ pid, signal })
          if (signal === 'SIGKILL' && pid === 5001) {
            rmSync(join(fakeProc, '5001'), { recursive: true, force: true })
          }
        },
      })
      assert.equal(res1.terminated, true)
      assert.equal(res1.uncertain, false)
      assert.equal(res1.reason, 'terminated_by_sigkill')
      assert.deepEqual(sent1, [
        { pid: 5001, signal: 'SIGTERM' },
        { pid: 5001, signal: 'SIGKILL' },
      ])

      // Case 2: tagged process survives SIGKILL -> uncertain: true!
      mkdirSync(join(fakeProc, '5003'), { recursive: true })
      writeFileSync(
        join(fakeProc, '5003/environ'),
        `${BENCH_QUEUE_JOB_ID_ENV}=bq-9-11223344\0`,
      )
      const res2 = await terminateJobProcesses(null, 'bq-9-11223344', {
        procRoot: fakeProc,
        selfPid: 999999,
        graceMs: 20,
        pollMs: 5,
        killFn: () => {
          // Process refuses to die
        },
      })
      assert.equal(res2.terminated, false)
      assert.equal(res2.uncertain, true)
      assert.match(res2.reason, /tagged_processes_survived_sigkill/)
    } finally {
      rmSync(fakeProc, { recursive: true, force: true })
    }
  })

  it('marks running jobs failed (interrupted_by_restart) without retry and pauses on uncertain cleanup', () => {
    const state = createInitialQueueState()
    resumeQueue(state)
    const job = enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 'in-flight', submittedBy: 5 })
    const live = state.jobs.find((j) => j.id === job.id)!
    live.status = 'running'
    live.startedAt = 1000
    live.proc = { bootId: 'b1', pid: 999, pgid: 999, startTicks: 123 }

    const details = new Map([[job.id, { uncertain: true, reason: 'sigterm_failed: EPERM' }]])
    const interrupted = markRunningJobsInterrupted(state, 2000, details)

    assert.equal(interrupted.length, 1)
    assert.equal(live.status, 'failed')
    assert.equal(live.proc, null)
    assert.equal(live.runToken, null)
    assert.equal(live.result?.reason, 'interrupted_by_restart')
    assert.equal(state.paused, true)
    assert.match(state.pauseReason ?? '', /uncertain cleanup/)
    // Never silently retried
    assert.equal(selectNextQueuedJob(state), null)
  })

  it('treats running job with proc === null as uncertain: true (pauses queue) during restart recovery', async () => {
    const fakeProc = mkdtempSync(join(tmpdir(), 'bq-nullproc-'))
    try {
      const state = createInitialQueueState()
      resumeQueue(state)

      // Job running with proc === null (crash before proc identity was recorded)
      const running = enqueueJob(state, { kind: 'kernel', commit: SHA_A, label: 'no-proc-running', submittedBy: 11 })
      const liveRun = state.jobs.find((j) => j.id === running.id)!
      liveRun.status = 'running'
      liveRun.startedAt = 1000
      liveRun.proc = null

      const detail = await recoverRunningJobProcess(liveRun.proc, liveRun.id, {
        procRoot: fakeProc,
        selfPid: 999999,
      })
      assert.equal(detail.uncertain, true)
      assert.match(detail.reason, /before process identity was recorded/)

      const interrupted = markRunningJobsInterrupted(
        state,
        2000,
        new Map([[liveRun.id, detail]]),
      )
      assert.equal(interrupted.length, 1)
      assert.equal(liveRun.status, 'failed')
      assert.equal(liveRun.result?.reason, 'interrupted_by_restart')
      // proc === null MUST be treated as uncertain: true and pause the queue!
      assert.equal(state.paused, true)
      assert.match(state.pauseReason ?? '', /uncertain cleanup/)
    } finally {
      rmSync(fakeProc, { recursive: true, force: true })
    }
  })
})

describe('git-pin CAS refs, cycle protocol check, and runner quarantine', () => {
  it('enforces create-only CAS pinCommit, compare-and-delete unpinCommit, and verifyCycleProtocol', async () => {
    const repo = mkdtempSync(join(tmpdir(), 'bq-gitpin-'))
    try {
      execFileSync('git', ['init', '-q'], { cwd: repo })
      execFileSync('git', ['config', 'user.email', 'test@example.com'], { cwd: repo })
      execFileSync('git', ['config', 'user.name', 'Test'], { cwd: repo })

      // Commit 1: old run_test_cycle.sh missing emit_fallback_receipt and EXTRA_BENCH_ARGS
      mkdirSync(join(repo, 'scripts'), { recursive: true })
      writeFileSync(join(repo, 'scripts', 'run_test_cycle.sh'), '#!/usr/bin/env bash\necho old\n')
      execFileSync('git', ['add', '.'], { cwd: repo })
      execFileSync('git', ['commit', '-q', '-m', 'old cycle script'], { cwd: repo })
      const oldSha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo, encoding: 'utf8' }).trim()

      await assert.rejects(
        () => verifyCycleProtocol(repo, oldSha),
        /incompatible scripts\/run_test_cycle\.sh/,
      )

      // Commit 2: compliant run_test_cycle.sh
      writeFileSync(
        join(repo, 'scripts', 'run_test_cycle.sh'),
        '#!/usr/bin/env bash\nemit_fallback_receipt() { :; }\nEXTRA_BENCH_ARGS=()\n',
      )
      execFileSync('git', ['add', '.'], { cwd: repo })
      execFileSync('git', ['commit', '-q', '-m', 'new cycle script'], { cwd: repo })
      const newSha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo, encoding: 'utf8' }).trim()

      await verifyCycleProtocol(repo, newSha)

      // Create-only CAS pin succeeds once and rejects duplicate ref name.
      await pinCommit(repo, 'bq-1-abcd1234', newSha)
      await assert.rejects(() => pinCommit(repo, 'bq-1-abcd1234', oldSha))

      // Compare-and-delete with wrong expected SHA does NOT delete the ref.
      await unpinCommit(repo, 'bq-1-abcd1234', oldSha)
      const stillPinned = execFileSync('git', ['rev-parse', '--verify', 'refs/bench-queue/bq-1-abcd1234'], {
        cwd: repo,
        encoding: 'utf8',
      }).trim()
      assert.equal(stillPinned, newSha)

      // Compare-and-delete with matching SHA deletes the ref.
      await unpinCommit(repo, 'bq-1-abcd1234', newSha)
      assert.throws(() =>
        execFileSync('git', ['rev-parse', '--verify', 'refs/bench-queue/bq-1-abcd1234'], {
          cwd: repo,
          stdio: 'ignore',
        }),
      )
    } finally {
      rmSync(repo, { recursive: true, force: true })
    }
  })

  it('quarantines uncollected cycle receipts and logs without clobbering', () => {
    const sandbox = mkdtempSync(join(tmpdir(), 'bq-quarantine-'))
    const runnerDir = join(sandbox, 'runner')
    const canonicalDir = join(sandbox, 'canonical')
    try {
      mkdirSync(join(runnerDir, 'results'), { recursive: true })
      writeFileSync(join(runnerDir, 'results', 'cycle-20261128-010203.json'), '{"ok":true}\n')
      writeFileSync(join(runnerDir, 'results', 'bench-queue-bq-1-aaaa1111.log'), 'partial log\n')

      const moved = quarantineRunnerResults(runnerDir, canonicalDir, 1700000000000)
      assert.equal(moved.length, 2)
      for (const name of moved) {
        assert.match(name, /^quarantine-/)
        assert.equal(existsSync(join(canonicalDir, name)), true)
      }
    } finally {
      rmSync(sandbox, { recursive: true, force: true })
    }
  })
})

describe('passive preflight parsers, canonical artifact publication, and runner execution', () => {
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

  it('publishes raw receipt + log + sidecar before runner worktree deletion, preserves latest.md, is idempotent, and rejects sidecar mismatch', () => {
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
      const job = enqueueJob(state, {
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

      // Re-running publication for the exact same jobId & commit is idempotent & no-clobber.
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

      // Sidecar mismatch (same jobId, different commit) MUST throw instead of returning stale provenance!
      assert.throws(
        () =>
          publishJobArtifacts({
            job: { ...job, commit: SHA_B },
            runnerDir,
            canonicalResultsDir,
            logBuffer,
            exitCode: 0,
            timedOut: false,
            durationMs: 100,
          }),
        /provenance mismatch/,
      )

      // A second job producing the exact same cycle filename with different bytes must NOT clobber.
      const runnerDir2 = join(sandbox, 'bench-runner-2')
      mkdirSync(join(runnerDir2, 'results'), { recursive: true })
      const collidingBytes = Buffer.from('{"mode":"probe","single_stream_tps":999.99}\n', 'utf8')
      writeFileSync(join(runnerDir2, 'results', receiptName), collidingBytes)

      const job2 = enqueueJob(state, {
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
      const job = enqueueJob(state, {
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

  it('does not wedge when child exits immediately before async onProcStarted resolves', async () => {
    const sandbox = mkdtempSync(join(tmpdir(), 'bench-queue-fastexit-'))
    const runnerDir = join(sandbox, 'bench-runner')
    const canonicalResultsDir = join(sandbox, 'canonical-results')
    const lockPath = join(sandbox, 'test-gb300.lock')
    mkdirSync(join(runnerDir, 'results'), { recursive: true })
    mkdirSync(canonicalResultsDir, { recursive: true })

    try {
      const state = createInitialQueueState()
      const job = enqueueJob(state, {
        kind: 'kernel',
        phase: 'eval',
        commit: SHA_A,
        label: 'fast-exit-1',
        submittedBy: 4203,
        expectedSeconds: 10,
      })
      job.command = [process.execPath, '-e', 'console.error("fast fail"); process.exit(1);']

      const result = await executeJobInRunner({
        job,
        runnerDir,
        canonicalResultsDir,
        lockPath,
        onProcStarted: async () => {
          // Deliberately slow callback so the child has already closed before this resolves.
          await new Promise((resolve) => setTimeout(resolve, 60))
        },
      })

      assert.equal(result.exitCode, 1)
      assert.equal(result.authoritativeOutcome, 'failed')
      assert.equal(result.reason, 'exit_code_1')
      assert.ok(result.logFile)
      const logContent = readFileSync(join(canonicalResultsDir, result.logFile!), 'utf8')
      assert.match(logContent, /fast fail/)
    } finally {
      rmSync(sandbox, { recursive: true, force: true })
    }
  })

  it('marks exit 0 without cycle receipt as failed (missing_receipt) while preserving log and sidecar', async () => {
    const sandbox = mkdtempSync(join(tmpdir(), 'bench-queue-noreceipt-'))
    const runnerDir = join(sandbox, 'bench-runner')
    const canonicalResultsDir = join(sandbox, 'canonical-results')
    const lockPath = join(sandbox, 'test-gb300.lock')
    mkdirSync(join(runnerDir, 'results'), { recursive: true })
    mkdirSync(canonicalResultsDir, { recursive: true })

    try {
      const state = createInitialQueueState()
      const job = enqueueJob(state, {
        kind: 'kernel',
        phase: 'eval',
        commit: SHA_A,
        label: 'missing-receipt-on-exit-0',
        submittedBy: 4203,
        expectedSeconds: 10,
      })
      job.command = [process.execPath, '-e', 'console.log("ok but forgot receipt"); process.exit(0);']

      const result = await executeJobInRunner({
        job,
        runnerDir,
        canonicalResultsDir,
        lockPath,
        onProcStarted: async () => {},
      })

      assert.equal(result.exitCode, 0)
      assert.equal(result.authoritativeOutcome, 'failed')
      assert.equal(result.reason, 'missing_receipt')
      assert.equal(result.receiptFile, null)
      assert.ok(result.logFile)
      assert.ok(result.sidecarFile)

      const sidecar = JSON.parse(
        readFileSync(join(canonicalResultsDir, result.sidecarFile!), 'utf8'),
      ) as SidecarProvenance
      assert.equal(sidecar.authoritativeOutcome, 'failed')
      assert.equal(sidecar.exitCode, 0)
      assert.equal(sidecar.receiptFile, null)
    } finally {
      rmSync(sandbox, { recursive: true, force: true })
    }
  })

  it('does not spawn child when AbortSignal is already aborted', async () => {
    const sandbox = mkdtempSync(join(tmpdir(), 'bench-queue-preabort-'))
    const runnerDir = join(sandbox, 'bench-runner')
    const canonicalResultsDir = join(sandbox, 'canonical-results')
    const lockPath = join(sandbox, 'test-gb300.lock')
    const sentinel = join(sandbox, 'should-not-exist')
    mkdirSync(join(runnerDir, 'results'), { recursive: true })
    mkdirSync(canonicalResultsDir, { recursive: true })

    try {
      const state = createInitialQueueState()
      const job = enqueueJob(state, {
        kind: 'kernel',
        phase: 'eval',
        commit: SHA_A,
        label: 'already-aborted',
        submittedBy: 4203,
        expectedSeconds: 10,
      })
      job.command = [
        process.execPath,
        '-e',
        `require("node:fs").writeFileSync(${JSON.stringify(sentinel)}, "spawned");`,
      ]

      const controller = new AbortController()
      controller.abort()

      let procStartedCalled = false
      const result = await executeJobInRunner({
        job,
        runnerDir,
        canonicalResultsDir,
        lockPath,
        signal: controller.signal,
        onProcStarted: async () => {
          procStartedCalled = true
        },
      })

      assert.equal(procStartedCalled, false)
      assert.equal(existsSync(sentinel), false)
      assert.equal(result.authoritativeOutcome, 'failed')
      assert.equal(result.reason, 'cancelled')
    } finally {
      rmSync(sandbox, { recursive: true, force: true })
    }
  })
})
