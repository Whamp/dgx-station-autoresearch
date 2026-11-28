import { join } from 'node:path'
import { BACKGROUND_CONTEXT } from '@earendil-works/chord/context'
import type { Context } from '@earendil-works/chord/context'
import type { JsonValue } from '@earendil-works/chord/json'
import {
  defineDoc,
  defineExtension,
  defineTool,
  ROOT_CONVERSATION_ID,
} from '@earendil-works/pi-durable'
import type { CheckpointInfo, ConversationId, Tx } from '@earendil-works/pi-durable'
import { arr, int, num, obj, oneOf, opt, str } from '@earendil-works/pi-schema'
import type { Annotations, Schema } from '@earendil-works/pi-schema'
import { ensureRunnerWorktree, pinCommit, unpinCommit, verifyCommit } from './git-pin.ts'
import { terminateOwnedProcessGroup } from './proc-guard.ts'
import {
  cancelJob,
  createInitialQueueState,
  markRunningJobsInterrupted,
  pauseQueue,
  resumeQueue,
  selectNextQueuedJob,
  submitJob,
  summarizeQueue,
  trimFinishedJobs,
} from './queue.ts'
import {
  evaluatePreflight,
  executeJobInRunner,
  probeAdvisoryLock,
  runPassiveGpuPreflight,
} from './runner.ts'
import {
  CACHE_STATES,
  GB300_LOCK_PATH,
  JOB_KINDS,
  JOB_PHASES,
  JOB_WORKLOADS,
  MAX_CYCLE_SECONDS,
  MIN_CONTEXT_FLOOR_TOKENS,
  MIN_CYCLE_SECONDS,
} from './types.shared.ts'
import type {
  BenchJob,
  BenchQueueState,
  CacheState,
  GpuPreflightSnapshot,
  JobKind,
  JobPhase,
  JobWorkload,
  QueueStatusSummary,
} from './types.shared.ts'

type MessagesService = {
  send(
    from: ConversationId,
    input: { to: string; text: string; reply: false },
    requestId: string,
    ctx: Context,
  ): Promise<number>
}

const MessagesApiRef: { readonly name: 'messages'; readonly service?: MessagesService } = {
  name: 'messages',
}

type ExtensionHost = {
  projectRoot: string
  home: string
  harness(): {
    commit<T>(fn: (tx: Tx) => Promise<T>, ctx: Context): Promise<T>
  }
  want<S>(api: { readonly name: string; readonly service?: S }): S | undefined
  resource<T>(key: string, create: () => T): T
  onOpen(
    cb: (opened: { defer(fn: () => void | Promise<void>): void }) => void | Promise<void>,
  ): void
  notice(message: string): void
}

type ActionCtx = {
  host: ExtensionHost
}

type BenchQueueRuntime = {
  draining: boolean
  activeAbort: AbortController | null
  activeJobId: string | null
}

function strEnum<const V extends readonly string[]>(
  values: V,
  options?: Annotations<V[number]>,
): Schema<V[number]> {
  return { ...oneOf(values, options), type: 'string' }
}

const checkpointEvery =
  (deltas: number) =>
  (_value: unknown, _ops: unknown, { deltasSinceBase }: CheckpointInfo) =>
    deltasSinceBase >= deltas

export const BenchQueueDoc = defineDoc<BenchQueueState>({
  kind: 'bench-queue.state',
  checkpointWhen: checkpointEvery(100),
  version: 1,
  scope: 'conversation',
  history: 'latest',
  fork: 'initial',
  initial: createInitialQueueState,
})

export const docs = [BenchQueueDoc]

export const pollActions = ['status']

export const actions = {
  async status(_args: JsonValue, ctx: ActionCtx): Promise<QueueStatusSummary> {
    return ctx.host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return summarizeQueue(state)
    }, BACKGROUND_CONTEXT)
  },
  async list(_args: JsonValue, ctx: ActionCtx): Promise<BenchJob[]> {
    return ctx.host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return state.jobs.map((j) => ({ ...j }))
    }, BACKGROUND_CONTEXT)
  },
}

async function notifyConversation(
  host: ExtensionHost,
  to: string,
  text: string,
  requestId: string,
): Promise<void> {
  const messages = host.want(MessagesApiRef)
  if (!messages) return
  try {
    await messages.send(
      ROOT_CONVERSATION_ID,
      { to, text, reply: false },
      requestId,
      BACKGROUND_CONTEXT,
    )
  } catch {
    // Non-fatal: notification failure must not break queue progression.
  }
}

function formatJobSummaryLine(job: BenchJob): string {
  const shortCommit = job.commit.slice(0, 12)
  const suffix =
    job.result?.receiptFile
      ? ` receipt=${job.result.receiptFile}`
      : job.result?.reason
        ? ` reason=${job.result.reason}`
        : ''
  return `${job.id} [${job.status}] ${job.kind}/${job.phase}/${job.workload} @${shortCommit} by #${job.submittedBy} "${job.label}"${suffix}`
}

function formatStatusText(summary: QueueStatusSummary): string {
  const lines: string[] = [
    `bench-queue: ${summary.paused ? 'PAUSED' : 'ACTIVE'}`,
  ]
  if (summary.pauseReason) lines.push(`pauseReason: ${summary.pauseReason}`)
  if (summary.blockedReason) lines.push(`blockedReason: ${summary.blockedReason}`)
  lines.push(
    `queued: ${summary.queuedCount}/${summary.limits.maxQueuedTotal} (max ${summary.limits.maxQueuedPerSubmitter}/submitter)`,
  )
  if (summary.running) {
    lines.push(`running: ${formatJobSummaryLine(summary.running)}`)
  }
  if (summary.queued.length > 0) {
    lines.push('queue:')
    for (const j of summary.queued) lines.push(`  - ${formatJobSummaryLine(j)}`)
  }
  if (summary.recentFinished.length > 0) {
    lines.push('recent:')
    for (const j of summary.recentFinished.slice(0, 5)) {
      lines.push(`  - ${formatJobSummaryLine(j)}`)
    }
  }
  return lines.join('\n')
}

export default function benchQueueExtension(host: ExtensionHost) {
  const runtime = host.resource<BenchQueueRuntime>('bench-queue.runtime', () => ({
    draining: false,
    activeAbort: null,
    activeJobId: null,
  }))
  runtime.draining ??= false
  runtime.activeAbort ??= null
  runtime.activeJobId ??= null

  let closed = false
  const runnerDir = join(host.home, 'bench-runner')
  const canonicalResultsDir = join(host.projectRoot, 'results')

  async function drainQueue(): Promise<void> {
    if (closed || runtime.draining) return
    runtime.draining = true
    try {
      while (!closed) {
        const nextJob = await host.harness().commit(async (tx) => {
          const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
          const selected = selectNextQueuedJob(state)
          return selected ? { ...selected } : null
        }, BACKGROUND_CONTEXT)

        if (!nextJob) break

        // Passive GPU preflight and advisory lock check for non-build jobs.
        let preflightSnapshot: GpuPreflightSnapshot | null = null
        if (nextJob.phase !== 'build') {
          const lockFree = await probeAdvisoryLock(GB300_LOCK_PATH)
          if (!lockFree) {
            const reason = `GB300 advisory lock ${GB300_LOCK_PATH} is currently held by another process`
            await host.harness().commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              state.paused = true
              state.pauseReason = reason
              state.blockedReason = reason
            }, BACKGROUND_CONTEXT)
            host.notice(`bench-queue paused: ${reason}`)
            await notifyConversation(
              host,
              `#${nextJob.submittedBy}`,
              `bench-queue paused before ${nextJob.id}: ${reason}. Job remains queued.`,
              `bench-queue:blocked:${nextJob.id}:${Date.now()}`,
            )
            break
          }

          try {
            preflightSnapshot = await runPassiveGpuPreflight()
          } catch (err) {
            const detail = err instanceof Error ? err.message : String(err)
            const reason = `Passive GB300 preflight failed: ${detail}`
            await host.harness().commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              state.paused = true
              state.pauseReason = reason
              state.blockedReason = reason
            }, BACKGROUND_CONTEXT)
            host.notice(`bench-queue paused: ${reason}`)
            break
          }

          const check = evaluatePreflight(preflightSnapshot, nextJob.hbmBoundGib)
          if (!check.ok) {
            const reason = check.reason ?? 'GB300 preflight blocked'
            await host.harness().commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              state.lastPreflight = preflightSnapshot
              state.paused = true
              state.pauseReason = reason
              state.blockedReason = reason
            }, BACKGROUND_CONTEXT)
            host.notice(`bench-queue paused: ${reason}`)
            await notifyConversation(
              host,
              `#${nextJob.submittedBy}`,
              `bench-queue paused before ${nextJob.id}: ${reason}. Job remains queued.`,
              `bench-queue:preflight:${nextJob.id}:${Date.now()}`,
            )
            break
          }
        }

        // Transition job to running in durable state.
        const claimed = await host.harness().commit(async (tx) => {
          const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
          if (state.paused) return null
          const target = state.jobs.find((j) => j.id === nextJob.id && j.status === 'queued')
          if (!target) return null
          target.status = 'running'
          target.startedAt = Date.now()
          target.preflight = preflightSnapshot
          if (preflightSnapshot) state.lastPreflight = preflightSnapshot
          state.blockedReason = null
          return { ...target }
        }, BACKGROUND_CONTEXT)

        if (!claimed) continue

        const abortController = new AbortController()
        runtime.activeAbort = abortController
        runtime.activeJobId = claimed.id

        let jobResult
        try {
          await ensureRunnerWorktree(host.projectRoot, runnerDir, claimed.commit)
          jobResult = await executeJobInRunner({
            job: claimed,
            runnerDir,
            canonicalResultsDir,
            lockPath: GB300_LOCK_PATH,
            signal: abortController.signal,
            onProcStarted: async (proc) => {
              await host.harness().commit(async (tx) => {
                const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
                const running = state.jobs.find((j) => j.id === claimed.id)
                if (running) running.proc = proc
              }, BACKGROUND_CONTEXT)
            },
          })
        } catch (err) {
          const detail = err instanceof Error ? err.message : String(err)
          jobResult = {
            authoritativeOutcome: 'failed' as const,
            exitCode: null,
            exitSignal: null,
            timedOut: false,
            durationMs: claimed.startedAt ? Math.max(0, Date.now() - claimed.startedAt) : 0,
            receiptFile: null,
            receiptSha256: null,
            logFile: null,
            logSha256: null,
            sidecarFile: null,
            binarySha256: null,
            reason: 'runner_error',
            error: detail,
          }
        } finally {
          runtime.activeAbort = null
          runtime.activeJobId = null
        }

        const finishedJob = await host.harness().commit(async (tx) => {
          const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
          const target = state.jobs.find((j) => j.id === claimed.id)
          if (!target) return null
          target.proc = null
          target.finishedAt = Date.now()
          target.result = jobResult
          if (target.status !== 'cancelled') {
            target.status = jobResult.authoritativeOutcome
          }
          trimFinishedJobs(state)
          return { ...target }
        }, BACKGROUND_CONTEXT)

        await unpinCommit(host.projectRoot, claimed.id)

        if (finishedJob) {
          const summaryMsg = [
            `bench-queue job ${finishedJob.id} finished: ${finishedJob.status}`,
            `kind=${finishedJob.kind}/${finishedJob.phase}/${finishedJob.workload} commit=${finishedJob.commit.slice(0, 12)}`,
            finishedJob.result?.receiptFile
              ? `receipt=results/${finishedJob.result.receiptFile}`
              : 'receipt=none',
            finishedJob.result?.sidecarFile
              ? `sidecar=results/${finishedJob.result.sidecarFile}`
              : null,
            finishedJob.result?.logFile ? `log=results/${finishedJob.result.logFile}` : null,
            finishedJob.result?.reason ? `reason=${finishedJob.result.reason}` : null,
          ]
            .filter(Boolean)
            .join(' | ')

          await notifyConversation(
            host,
            `#${finishedJob.submittedBy}`,
            summaryMsg,
            `bench-queue:done:${finishedJob.id}`,
          )
        }
      }
    } finally {
      runtime.draining = false
    }
  }

  function scheduleDrain(): void {
    if (closed || runtime.draining) return
    void drainQueue()
  }

  host.onOpen(async (opened) => {
    closed = false
    opened.defer(() => {
      closed = true
    })

    // Crash recovery: inspect any job left in `running` state before this open.
    const runningJobs = await host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return state.jobs.filter((j) => j.status === 'running').map((j) => ({ ...j }))
    }, BACKGROUND_CONTEXT)

    if (runningJobs.length > 0) {
      const details = new Map<string, { uncertain: boolean; reason: string }>()
      for (const job of runningJobs) {
        if (job.proc) {
          const term = await terminateOwnedProcessGroup(job.proc)
          details.set(job.id, {
            uncertain: term.uncertain,
            reason: `Interrupted by restart (${term.reason})`,
          })
        } else {
          details.set(job.id, {
            uncertain: false,
            reason: 'Interrupted by restart before process identity was recorded',
          })
        }
      }

      const interrupted = await host.harness().commit(async (tx) => {
        const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
        const list = markRunningJobsInterrupted(state, Date.now(), details)
        trimFinishedJobs(state)
        return list
      }, BACKGROUND_CONTEXT)

      for (const job of interrupted) {
        await unpinCommit(host.projectRoot, job.id)
        await notifyConversation(
          host,
          `#${job.submittedBy}`,
          `bench-queue job ${job.id} marked failed (interrupted_by_restart) after host restart; not retried automatically.`,
          `bench-queue:interrupted:${job.id}`,
        )
      }
    }

    // Never auto-drain while paused (default initial state is paused: true).
    const isPaused = await host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return state.paused
    }, BACKGROUND_CONTEXT)
    if (!isPaused) {
      scheduleDrain()
    }
  })

  return defineExtension({
    name: 'bench-queue',
    tools: [
      defineTool({
        name: 'bench_queue',
        description:
          'Serialized GB300 benchmark/correctness/profile queue (<=300s bounded cycles, zero LLM tokens per job). Actions: submit, status, list, cancel, pause, resume.',
        parameters: obj({
          action: strEnum(['submit', 'status', 'list', 'cancel', 'pause', 'resume']),
          kind: opt(strEnum(JOB_KINDS)),
          phase: opt(strEnum(JOB_PHASES)),
          workload: opt(strEnum(JOB_WORKLOADS)),
          commit: opt(str()),
          baseCommit: opt(str()),
          label: opt(str()),
          expectedSeconds: opt(int({ minimum: MIN_CYCLE_SECONDS, maximum: MAX_CYCLE_SECONDS })),
          hbmBoundGib: opt(num({ minimum: 0, maximum: 256 })),
          concurrencies: opt(arr(int({ minimum: 1, maximum: 8 }))),
          maxOutputTokens: opt(int({ minimum: 1, maximum: 4096 })),
          cacheState: opt(strEnum(CACHE_STATES)),
          contextFloorTokens: opt(int({ minimum: MIN_CONTEXT_FLOOR_TOKENS })),
          unmeasured: opt(arr(str())),
          jobId: opt(str()),
          reason: opt(str()),
        }),
        execute: async (args, api, ctx) => {
          if (args.action === 'status') {
            const summary = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              return summarizeQueue(state)
            }, ctx)
            return { output: [{ type: 'text', text: formatStatusText(summary) }] }
          }

          if (args.action === 'list') {
            const jobs = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              return state.jobs.map((j) => ({ ...j }))
            }, ctx)
            const text =
              jobs.length === 0
                ? 'bench-queue: no jobs recorded.'
                : jobs.map(formatJobSummaryLine).join('\n')
            return { output: [{ type: 'text', text }] }
          }

          if (args.action === 'pause') {
            const summary = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              pauseQueue(state, args.reason)
              return summarizeQueue(state)
            }, ctx)
            return { output: [{ type: 'text', text: formatStatusText(summary) }] }
          }

          if (args.action === 'resume') {
            const summary = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              resumeQueue(state)
              return summarizeQueue(state)
            }, ctx)
            scheduleDrain()
            return { output: [{ type: 'text', text: formatStatusText(summary) }] }
          }

          if (args.action === 'cancel') {
            if (!args.jobId) throw new Error('jobId is required for cancel')
            const { job, wasRunning } = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              return cancelJob(state, args.jobId!)
            }, ctx)

            if (wasRunning) {
              if (runtime.activeJobId === job.id && runtime.activeAbort) {
                runtime.activeAbort.abort()
              } else if (job.proc) {
                await terminateOwnedProcessGroup(job.proc)
              }
            }
            await unpinCommit(host.projectRoot, job.id)
            return {
              output: [{ type: 'text', text: `Cancelled ${formatJobSummaryLine(job)}` }],
            }
          }

          // action === 'submit'
          if (!args.kind) throw new Error('kind is required for submit')
          if (!args.commit) throw new Error('commit (40-hex SHA) is required for submit')
          if (!args.label) throw new Error('label is required for submit')

          const verifiedCommit = await verifyCommit(host.projectRoot, args.commit)
          const verifiedBase = args.baseCommit
            ? await verifyCommit(host.projectRoot, args.baseCommit)
            : null

          const submitted = await api.commit(async (tx) => {
            const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
            const job = submitJob(state, {
              kind: args.kind as JobKind,
              phase: args.phase as JobPhase | undefined,
              workload: args.workload as JobWorkload | undefined,
              commit: verifiedCommit,
              baseCommit: verifiedBase,
              label: args.label!,
              submittedBy: api.conversationId,
              expectedSeconds: args.expectedSeconds,
              hbmBoundGib: args.hbmBoundGib,
              concurrencies: args.concurrencies,
              maxOutputTokens: args.maxOutputTokens,
              cacheState: args.cacheState as CacheState | undefined,
              contextFloorTokens: args.contextFloorTokens,
              unmeasured: args.unmeasured,
            })
            return { job, paused: state.paused }
          }, ctx)

          try {
            await pinCommit(host.projectRoot, submitted.job.id, submitted.job.commit)
          } catch (err) {
            // Roll back queued job if pinning fails so no unpinned job runs.
            await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              cancelJob(state, submitted.job.id)
            }, ctx)
            throw err
          }

          if (!submitted.paused) {
            scheduleDrain()
          }

          const note = submitted.paused
            ? ' (queue is currently PAUSED; job will wait until resumed)'
            : ''
          return {
            output: [
              {
                type: 'text',
                text: `Queued ${formatJobSummaryLine(submitted.job)}${note}`,
              },
            ],
          }
        },
      }),
    ],
  })
}
