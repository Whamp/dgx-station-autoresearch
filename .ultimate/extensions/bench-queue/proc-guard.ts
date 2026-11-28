import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { ProcIdentity } from './types.shared.ts'

export function readBootId(procRoot: string = '/proc'): string {
  const raw = readFileSync(join(procRoot, 'sys/kernel/random/boot_id'), 'utf8').trim()
  if (!raw) throw new Error('Empty /proc/sys/kernel/random/boot_id')
  return raw
}

/**
 * Parse field 22 (`starttime`, in clock ticks since boot) from `/proc/<pid>/stat`.
 * The process name `comm` (field 2) is wrapped in parentheses and may itself contain
 * spaces or parentheses, so we locate the last `)` and index from field 3 (`state` = index 0).
 * Field 22 is index 22 - 3 = 19.
 */
export function parseProcStatStartTicks(statContent: string): number {
  const closeParen = statContent.lastIndexOf(')')
  if (closeParen === -1) {
    throw new Error('Malformed /proc/<pid>/stat: missing closing parenthesis')
  }
  const rest = statContent.slice(closeParen + 1).trim()
  const fields = rest.split(/\s+/)
  if (fields.length <= 19) {
    throw new Error(`Malformed /proc/<pid>/stat: expected >= 20 trailing fields, got ${fields.length}`)
  }
  const rawTicks = fields[19]
  if (!rawTicks || !/^\d+$/.test(rawTicks)) {
    throw new Error(`Malformed /proc/<pid>/stat starttime field: ${String(rawTicks)}`)
  }
  const ticks = Number(rawTicks)
  if (!Number.isSafeInteger(ticks) || ticks < 0) {
    throw new Error(`Invalid /proc/<pid>/stat starttime value: ${rawTicks}`)
  }
  return ticks
}

export function readProcStartTicks(pid: number, procRoot: string = '/proc'): number | null {
  if (!Number.isInteger(pid) || pid <= 0) {
    throw new Error(`Invalid PID: ${pid}`)
  }
  try {
    const content = readFileSync(join(procRoot, String(pid), 'stat'), 'utf8')
    return parseProcStatStartTicks(content)
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ENOENT' || code === 'ESRCH') {
      return null
    }
    throw err
  }
}

export function captureProcIdentity(
  pid: number,
  pgid: number,
  procRoot: string = '/proc',
): ProcIdentity {
  const bootId = readBootId(procRoot)
  const startTicks = readProcStartTicks(pid, procRoot)
  if (startTicks === null) {
    throw new Error(`Process ${pid} vanished before /proc/<pid>/stat could be captured`)
  }
  return { bootId, pid, pgid, startTicks }
}

export type OwnershipCheck = {
  alive: boolean
  owned: boolean
  uncertain: boolean
  reason: string
}

export function verifyProcOwnership(
  identity: ProcIdentity,
  procRoot: string = '/proc',
): OwnershipCheck {
  let currentBootId: string
  try {
    currentBootId = readBootId(procRoot)
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    return {
      alive: true,
      owned: false,
      uncertain: true,
      reason: `boot_id_unreadable: ${detail}`,
    }
  }

  if (currentBootId !== identity.bootId) {
    return {
      alive: false,
      owned: false,
      uncertain: false,
      reason: 'boot_id_changed',
    }
  }

  let currentTicks: number | null
  try {
    currentTicks = readProcStartTicks(identity.pid, procRoot)
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    return {
      alive: true,
      owned: false,
      uncertain: true,
      reason: `proc_stat_unreadable: ${detail}`,
    }
  }

  if (currentTicks === null) {
    return {
      alive: false,
      owned: false,
      uncertain: false,
      reason: 'process_exited',
    }
  }

  if (currentTicks !== identity.startTicks) {
    return {
      alive: false,
      owned: false,
      uncertain: false,
      reason: 'pid_reused',
    }
  }

  return {
    alive: true,
    owned: true,
    uncertain: false,
    reason: 'verified_owner',
  }
}

export type TerminateResult = {
  terminated: boolean
  uncertain: boolean
  reason: string
}

export async function terminateOwnedProcessGroup(
  identity: ProcIdentity,
  options?: {
    procRoot?: string
    killFn?: (pid: number, signal: NodeJS.Signals) => void
    graceMs?: number
    pollMs?: number
  },
): Promise<TerminateResult> {
  const procRoot = options?.procRoot ?? '/proc'
  const killFn = options?.killFn ?? ((pid: number, signal: NodeJS.Signals) => process.kill(pid, signal))
  const graceMs = options?.graceMs ?? 2000
  const pollMs = options?.pollMs ?? 100

  const initial = verifyProcOwnership(identity, procRoot)
  if (initial.uncertain) {
    return { terminated: false, uncertain: true, reason: initial.reason }
  }
  if (!initial.alive || !initial.owned) {
    return { terminated: false, uncertain: false, reason: initial.reason }
  }

  const targetPgid = -Math.abs(identity.pgid)
  try {
    killFn(targetPgid, 'SIGTERM')
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ESRCH') {
      return { terminated: false, uncertain: false, reason: 'process_group_already_exited' }
    }
    const detail = err instanceof Error ? err.message : String(err)
    return { terminated: false, uncertain: true, reason: `sigterm_failed: ${detail}` }
  }

  const deadline = Date.now() + graceMs
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, pollMs))
    const check = verifyProcOwnership(identity, procRoot)
    if (check.uncertain) {
      return { terminated: false, uncertain: true, reason: check.reason }
    }
    if (!check.alive || !check.owned) {
      return { terminated: true, uncertain: false, reason: 'terminated_by_sigterm' }
    }
  }

  const beforeKill = verifyProcOwnership(identity, procRoot)
  if (beforeKill.uncertain) {
    return { terminated: false, uncertain: true, reason: beforeKill.reason }
  }
  if (!beforeKill.alive || !beforeKill.owned) {
    return { terminated: true, uncertain: false, reason: 'terminated_by_sigterm' }
  }

  try {
    killFn(targetPgid, 'SIGKILL')
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ESRCH') {
      return { terminated: true, uncertain: false, reason: 'terminated_before_sigkill' }
    }
    const detail = err instanceof Error ? err.message : String(err)
    return { terminated: false, uncertain: true, reason: `sigkill_failed: ${detail}` }
  }

  await new Promise((resolve) => setTimeout(resolve, Math.min(pollMs, 100)))
  const afterKill = verifyProcOwnership(identity, procRoot)
  if (afterKill.uncertain) {
    return { terminated: false, uncertain: true, reason: afterKill.reason }
  }
  if (afterKill.alive && afterKill.owned) {
    return { terminated: false, uncertain: true, reason: 'still_alive_after_sigkill' }
  }
  return { terminated: true, uncertain: false, reason: 'terminated_by_sigkill' }
}
