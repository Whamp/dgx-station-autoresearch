import { execFile as execFileCb } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { promisify } from 'node:util'
import { normalizeHexSha40 } from './queue.ts'

const execFile = promisify(execFileCb)

const GIT_TIMEOUT_MS = 30_000
const SETUP_TIMEOUT_MS = 120_000
const SAFE_JOB_ID = /^[a-z0-9-]+$/

function assertSafeJobId(jobId: string): void {
  if (!SAFE_JOB_ID.test(jobId)) {
    throw new Error(`Invalid jobId for git ref: ${jobId}`)
  }
}

async function runGit(args: string[], timeoutMs: number = GIT_TIMEOUT_MS): Promise<string> {
  const { stdout } = await execFile('git', args, {
    timeout: timeoutMs,
    maxBuffer: 4 * 1024 * 1024,
  })
  return stdout.trim()
}

export async function verifyCommit(projectRoot: string, sha: string): Promise<string> {
  const normalized = normalizeHexSha40(sha, 'commit')
  let resolved: string
  try {
    resolved = await runGit(['-C', projectRoot, 'rev-parse', '--verify', `${normalized}^{commit}`])
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    throw new Error(`Commit ${normalized} not found in ${projectRoot}: ${detail}`)
  }
  return normalizeHexSha40(resolved, 'resolved commit')
}

export async function pinCommit(
  projectRoot: string,
  jobId: string,
  commit: string,
): Promise<string> {
  assertSafeJobId(jobId)
  const normalized = normalizeHexSha40(commit, 'commit')
  const refName = `refs/bench-queue/${jobId}`
  await runGit(['-C', projectRoot, 'update-ref', refName, normalized])
  return refName
}

export async function unpinCommit(projectRoot: string, jobId: string): Promise<void> {
  assertSafeJobId(jobId)
  const refName = `refs/bench-queue/${jobId}`
  try {
    await runGit(['-C', projectRoot, 'update-ref', '-d', refName])
  } catch {
    // Best-effort cleanup; ref may already have been deleted.
  }
}

export async function ensureRunnerWorktree(
  projectRoot: string,
  runnerDir: string,
  commit: string,
): Promise<void> {
  const normalized = normalizeHexSha40(commit, 'commit')
  const gitMarker = join(runnerDir, '.git')

  if (!existsSync(gitMarker)) {
    mkdirSync(dirname(runnerDir), { recursive: true })
    // Prune stale worktree metadata in case a previous runner directory was removed manually.
    try {
      await runGit(['-C', projectRoot, 'worktree', 'prune'])
    } catch {
      // Non-fatal
    }
    await runGit(['-C', projectRoot, 'worktree', 'add', '--detach', runnerDir, normalized], 60_000)
    await runWorktreeSetupIfPresent(projectRoot, runnerDir)
    return
  }

  await runGit(['-C', runnerDir, 'reset', '--hard'])
  // Preserve runner's target/ and models/ across runs while removing stale untracked artifacts.
  await runGit(['-C', runnerDir, 'clean', '-fdx', '-e', 'target', '-e', 'models'])
  await runGit(['-C', runnerDir, 'checkout', '--detach', normalized])

  const modelLink = join(runnerDir, 'models', 'deepseek-4.1-flash-1017')
  if (!existsSync(modelLink)) {
    await runWorktreeSetupIfPresent(projectRoot, runnerDir)
  }
}

async function runWorktreeSetupIfPresent(projectRoot: string, runnerDir: string): Promise<void> {
  const setupScript = join(runnerDir, '.ultimate', 'worktree-setup.sh')
  if (!existsSync(setupScript)) return
  await execFile('sh', ['-e', '.ultimate/worktree-setup.sh'], {
    cwd: runnerDir,
    timeout: SETUP_TIMEOUT_MS,
    maxBuffer: 4 * 1024 * 1024,
    env: {
      ...process.env,
      ULTIMATE_SOURCE: projectRoot,
    },
  })
}

export function cleanupRunnerResults(runnerDir: string): void {
  const resultsDir = join(runnerDir, 'results')
  if (!existsSync(resultsDir)) return
  for (const entry of readdirSync(resultsDir)) {
    if (
      (entry.startsWith('cycle-') && entry.endsWith('.json')) ||
      entry === 'latest.md' ||
      entry.startsWith('bench-queue-')
    ) {
      rmSync(join(resultsDir, entry), { force: true })
    }
  }
}
