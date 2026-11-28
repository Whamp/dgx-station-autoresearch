#!/usr/bin/env bun
/**
 * CPU-only SM103a static compiler resource & SASS audit for crates/ds-cuda/csrc.
 *
 * Performs ZERO GPU allocations, kernel launches, or profiling.
 * Mirrors the exact nvcc flags in crates/ds-cuda/build.rs and compares:
 *   1. baseline (exact build.rs flags)
 *   2. verbose  (+ -Xptxas=-v)
 *   3. lineinfo (+ -Xptxas=-v -lineinfo, when --compare-lineinfo is enabled)
 *
 * Usage:
 *   bun scripts/sm103_static_audit.ts --out-dir <new-dir> [--work-dir <tmp>] [--no-lineinfo]
 */

import { createHash } from "crypto";
import { spawn, spawnSync } from "child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "fs";
import { join, resolve } from "path";

const CUDA_BIN = "/usr/local/cuda/bin";
const NVCC = join(CUDA_BIN, "nvcc");
const CUOBJDUMP = join(CUDA_BIN, "cuobjdump");
const CUDA_INC = "/usr/local/cuda/include";

// Must stay aligned with crates/ds-cuda/build.rs
const CU_STEMS = [
  "ds_norm_rope",
  "ds_quant_gemm",
  "ds_attention",
  "ds_moe",
  "ds_cublaslt",
  "ds_megakernel",
] as const;

const COMMON_HEADERS = [
  "crates/ds-cuda/csrc/ds_kernels.h",
  "crates/ds-cuda/csrc/ds_common.cuh",
] as const;

const BUILD_RS_NVCC_FLAGS = [
  "-gencode=arch=compute_103a,code=sm_103a",
  "-O3",
  "--use_fast_math",
  "-std=c++20",
  "-Xcompiler",
  "-fPIC,-O3,-mcpu=neoverse-v2",
  "-I",
  "crates/ds-cuda/csrc",
  "-I",
  CUDA_INC,
];

interface PtxasKernel {
  name: string;
  arch: string;
  regs: number;
  barriers: number;
  smemBytes: number;
  stackFrameBytes: number;
  spillStoreBytes: number;
  spillLoadBytes: number;
  cmem: string;
}

interface SassStats {
  name: string;
  insts: number;
  ldl: number;
  stl: number;
  ldg: number;
  stg: number;
  lds: number;
  lds128: number;
  sts: number;
  bar: number;
  shfl: number;
  mufu: number;
  mma: number;
  tma: number;
  f2fpE2m1: number;
  hfma2: number;
  shf: number;
  lop3: number;
  prmt: number;
  bra: number;
  sassSha256: string;
}

function sha256File(p: string): string {
  return createHash("sha256").update(readFileSync(p)).digest("hex");
}

function sha256Text(s: string): string {
  return createHash("sha256").update(s).digest("hex");
}

function runCmdSync(bin: string, args: string[]): string {
  const res = spawnSync(bin, args, { encoding: "utf8" });
  if (res.status !== 0) {
    throw new Error(`${bin} ${args.join(" ")} failed (exit ${res.status}): ${res.stderr}`);
  }
  return (res.stdout || "").trim();
}

function runAsync(bin: string, args: string[]): Promise<{ stdout: string; stderr: string; code: number }> {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(bin, args, { stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => resolvePromise({ stdout, stderr, code: code ?? 1 }));
  });
}

function parsePtxasLog(txt: string): PtxasKernel[] {
  const kernels: PtxasKernel[] = [];
  let cur: PtxasKernel | null = null;
  for (const line of txt.split("\n")) {
    let m = line.match(/Compiling entry function '([^']+)' for '([^']+)'/);
    if (m) {
      cur = {
        name: m[1],
        arch: m[2],
        regs: 0,
        barriers: 0,
        smemBytes: 0,
        stackFrameBytes: 0,
        spillStoreBytes: 0,
        spillLoadBytes: 0,
        cmem: "",
      };
      kernels.push(cur);
      continue;
    }
    if (!cur) continue;
    m = line.match(/(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads/);
    if (m) {
      cur.stackFrameBytes = Number(m[1]);
      cur.spillStoreBytes = Number(m[2]);
      cur.spillLoadBytes = Number(m[3]);
    }
    m = line.match(/Used (\d+) registers(?:, used (\d+) barriers)?(?:, (\d+) bytes smem)?(?:, (.*))?/);
    if (m) {
      cur.regs = Number(m[1]);
      if (m[2]) cur.barriers = Number(m[2]);
      if (m[3]) cur.smemBytes = Number(m[3]);
      if (m[4]) cur.cmem = m[4].trim();
    }
  }
  return kernels;
}

function parseSass(txt: string): Record<string, SassStats> {
  const funcs: Record<string, SassStats> = {};
  let cur: SassStats | null = null;
  let curInstLines: string[] = [];

  const finalize = () => {
    if (cur) {
      cur.sassSha256 = sha256Text(curInstLines.join("\n"));
    }
  };

  for (const line of txt.split("\n")) {
    const fm = line.match(/Function\s*:\s*(\S+)/);
    if (fm) {
      finalize();
      cur = {
        name: fm[1],
        insts: 0,
        ldl: 0,
        stl: 0,
        ldg: 0,
        stg: 0,
        lds: 0,
        lds128: 0,
        sts: 0,
        bar: 0,
        shfl: 0,
        mufu: 0,
        mma: 0,
        tma: 0,
        f2fpE2m1: 0,
        hfma2: 0,
        shf: 0,
        lop3: 0,
        prmt: 0,
        bra: 0,
        sassSha256: "",
      };
      curInstLines = [];
      funcs[fm[1]] = cur;
      continue;
    }
    if (!cur) continue;
    const im = line.match(/^\s*\/\*[0-9a-f]+\*\/\s+(.*?)\s*;/);
    if (im) {
      const raw = im[1].trim();
      curInstLines.push(raw);
      const op = raw.replace(/^@!?P\d+\s+/, "").trim();
      cur.insts++;
      if (/^LDL(\b|\.)/.test(op)) cur.ldl++;
      else if (/^STL(\b|\.)/.test(op)) cur.stl++;
      else if (/^LDG(\b|\.)/.test(op)) cur.ldg++;
      else if (/^STG(\b|\.)/.test(op)) cur.stg++;
      else if (/^LDS\.128\b/.test(op)) cur.lds128++;
      else if (/^LDS(\b|\.)/.test(op)) cur.lds++;
      else if (/^STS(\b|\.)/.test(op)) cur.sts++;
      else if (/^(BAR|BSYNC|MEMBAR|FENCE|SYNCS)\b/.test(op)) cur.bar++;
      else if (/^SHFL\b/.test(op)) cur.shfl++;
      else if (/^MUFU\b/.test(op)) cur.mufu++;
      else if (/^(HMMA|IMMA|QMMA|OMMA|DMMA|BMMA|UTCMMA|UTCQMMA|UTCHMMA|UTCOMMA|TCGEN)/.test(op)) cur.mma++;
      else if (/^(UTMA|TMA|LDGSTS|CPASYNC)/.test(op)) cur.tma++;
      else if (/^F2FP\.F16\.E2M1/.test(op)) cur.f2fpE2m1++;
      else if (/^HFMA2\b/.test(op)) cur.hfma2++;
      else if (/^SHF\./.test(op)) cur.shf++;
      else if (/^LOP3\b/.test(op)) cur.lop3++;
      else if (/^PRMT\b/.test(op)) cur.prmt++;
      else if (/^BRA\b/.test(op)) cur.bra++;
    }
  }
  finalize();
  return funcs;
}

function parseArgs(argv: string[]) {
  let outDir = "";
  let workDir = "target/sm103-audit-work";
  let compareLineinfo = true;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--out-dir") outDir = argv[++i] ?? "";
    else if (a === "--work-dir") workDir = argv[++i] ?? workDir;
    else if (a === "--no-lineinfo") compareLineinfo = false;
    else throw new Error(`Unknown argument: ${a}`);
  }
  if (!outDir) {
    throw new Error("Missing required --out-dir <path>");
  }
  return { outDir: resolve(outDir), workDir: resolve(workDir), compareLineinfo };
}

async function main() {
  const { outDir, workDir, compareLineinfo } = parseArgs(process.argv.slice(2));

  // Strict no-clobber: refuse if outDir already exists and is non-empty
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    throw new Error(`Refusing to clobber existing non-empty --out-dir: ${outDir}`);
  }
  mkdirSync(join(outDir, "raw"), { recursive: true });

  const runWorkDir = join(workDir, `run-${Date.now()}-${process.pid}`);
  const baseDir = join(runWorkDir, "baseline");
  const verbDir = join(runWorkDir, "verbose");
  const liDir = join(runWorkDir, "lineinfo");
  mkdirSync(baseDir, { recursive: true });
  mkdirSync(verbDir, { recursive: true });
  if (compareLineinfo) mkdirSync(liDir, { recursive: true });

  const compilerVersions = {
    nvcc: runCmdSync(NVCC, ["--version"]),
    ptxas: runCmdSync(join(CUDA_BIN, "ptxas"), ["--version"]),
    cuobjdump: runCmdSync(CUOBJDUMP, ["--version"]),
    nvdisasm: runCmdSync(join(CUDA_BIN, "nvdisasm"), ["--version"]),
  };
  writeFileSync(
    join(outDir, "raw", "compiler_versions.txt"),
    Object.entries(compilerVersions)
      .map(([k, v]) => `=== ${k} ===\n${v}\n`)
      .join("\n"),
  );

  const gitSha = runCmdSync("git", ["rev-parse", "HEAD"]);
  const gitStatus = runCmdSync("git", ["status", "--porcelain"]);
  const gitDirty = gitStatus.length > 0;
  if (gitDirty) {
    const diff = spawnSync("git", ["diff", "--", "crates/ds-cuda/"], { encoding: "utf8" }).stdout || "";
    writeFileSync(join(outDir, "raw", "git_diff_ds_cuda.patch"), diff);
  }

  const sourceHashes: Record<string, string> = {};
  for (const h of COMMON_HEADERS) sourceHashes[h] = sha256File(h);
  for (const stem of CU_STEMS) {
    const p = `crates/ds-cuda/csrc/${stem}.cu`;
    sourceHashes[p] = sha256File(p);
  }
  sourceHashes["crates/ds-cuda/build.rs"] = sha256File("crates/ds-cuda/build.rs");

  // Compile all 6 TUs in parallel (CPU-only)
  const compileTasks: Promise<void>[] = [];
  const warnings: Record<string, string> = {};

  for (const stem of CU_STEMS) {
    const src = `crates/ds-cuda/csrc/${stem}.cu`;
    compileTasks.push(
      runAsync(NVCC, ["-c", src, "-o", join(baseDir, `${stem}.o`), ...BUILD_RS_NVCC_FLAGS]).then((r) => {
        if (r.code !== 0) throw new Error(`nvcc baseline failed for ${stem}:\n${r.stderr}`);
        if (r.stderr.trim()) warnings[stem] = r.stderr.trim();
      }),
    );
    compileTasks.push(
      runAsync(NVCC, ["-c", src, "-o", join(verbDir, `${stem}.o`), ...BUILD_RS_NVCC_FLAGS, "-Xptxas=-v"]).then((r) => {
        if (r.code !== 0) throw new Error(`nvcc -Xptxas=-v failed for ${stem}:\n${r.stderr}`);
        writeFileSync(join(outDir, "raw", `${stem}.ptxas.log`), r.stderr);
      }),
    );
    if (compareLineinfo) {
      compileTasks.push(
        runAsync(NVCC, [
          "-c",
          src,
          "-o",
          join(liDir, `${stem}.o`),
          ...BUILD_RS_NVCC_FLAGS,
          "-Xptxas=-v",
          "-lineinfo",
        ]).then((r) => {
          if (r.code !== 0) throw new Error(`nvcc -lineinfo failed for ${stem}:\n${r.stderr}`);
          writeFileSync(join(outDir, "raw", `${stem}.lineinfo.ptxas.log`), r.stderr);
        }),
      );
    }
  }
  await Promise.all(compileTasks);

  // Extract cuobjdump resource usage and SASS in parallel
  const objectHashes: Record<string, { baselineObj: string; verboseObj: string; lineinfoObj?: string }> = {};
  const kernels: Array<PtxasKernel & SassStats & { tu: string; verboseSassMatch: boolean; lineinfoSassMatch?: boolean }> =
    [];
  const verboseDiffs: string[] = [];
  const lineinfoDiffs: string[] = [];

  for (const stem of CU_STEMS) {
    const bObj = join(baseDir, `${stem}.o`);
    const vObj = join(verbDir, `${stem}.o`);
    const liObj = join(liDir, `${stem}.o`);

    objectHashes[stem] = {
      baselineObj: sha256File(bObj),
      verboseObj: sha256File(vObj),
      ...(compareLineinfo ? { lineinfoObj: sha256File(liObj) } : {}),
    };

    const [resOut, bSassOut, vSassOut, liSassOut] = await Promise.all([
      runAsync(CUOBJDUMP, ["--dump-resource-usage", bObj]),
      runAsync(CUOBJDUMP, ["-sass", bObj]),
      runAsync(CUOBJDUMP, ["-sass", vObj]),
      compareLineinfo ? runAsync(CUOBJDUMP, ["-sass", liObj]) : Promise.resolve({ stdout: "", stderr: "", code: 0 }),
    ]);
    if (resOut.code !== 0 || bSassOut.code !== 0 || vSassOut.code !== 0 || liSassOut.code !== 0) {
      throw new Error(`cuobjdump failed for ${stem}`);
    }
    writeFileSync(join(outDir, "raw", `${stem}.res.txt`), resOut.stdout);

    const ptxKernels = parsePtxasLog(readFileSync(join(outDir, "raw", `${stem}.ptxas.log`), "utf8"));
    const bSass = parseSass(bSassOut.stdout);
    const vSass = parseSass(vSassOut.stdout);
    const liSass = compareLineinfo ? parseSass(liSassOut.stdout) : {};

    for (const pk of ptxKernels) {
      const bs = bSass[pk.name];
      const vs = vSass[pk.name];
      const ls = compareLineinfo ? liSass[pk.name] : undefined;
      if (!bs || !vs) {
        throw new Error(`Missing SASS for ${pk.name} in ${stem}`);
      }
      const verboseSassMatch = bs.sassSha256 === vs.sassSha256;
      if (!verboseSassMatch) verboseDiffs.push(`${stem}:${pk.name}`);

      let lineinfoSassMatch: boolean | undefined;
      if (compareLineinfo) {
        lineinfoSassMatch = Boolean(ls && bs.sassSha256 === ls.sassSha256);
        if (!lineinfoSassMatch) lineinfoDiffs.push(`${stem}:${pk.name}`);
      }

      kernels.push({
        tu: stem,
        ...pk,
        ...bs,
        verboseSassMatch,
        ...(compareLineinfo ? { lineinfoSassMatch } : {}),
      });
    }
  }

  // Clean up private scratch work directory
  rmSync(runWorkDir, { recursive: true, force: true });

  kernels.sort(
    (a, b) =>
      b.spillStoreBytes + b.spillLoadBytes - (a.spillStoreBytes + a.spillLoadBytes) ||
      b.stackFrameBytes - a.stackFrameBytes ||
      b.regs - a.regs ||
      b.insts - a.insts,
  );

  const report = {
    schema_version: 1,
    generated_at_iso: new Date().toISOString(),
    gpu_execution: "NONE (CPU-only nvcc + cuobjdump static audit)",
    caveats: [
      "Static local-memory stack frame allocation is not dynamic local-memory traffic.",
      "Register counts and zero static spills do not prove stall-free execution on hardware.",
      "Object (.o) SHA-256 hashes include host ELF metadata/timestamps; GPU codegen identity is verified via per-kernel SASS SHA-256.",
    ],
    revision: { git_sha: gitSha, git_dirty: gitDirty },
    nvcc_flags: BUILD_RS_NVCC_FLAGS,
    source_sha256: sourceHashes,
    object_sha256: objectHashes,
    compiler_warnings: warnings,
    summary: {
      total_tus: CU_STEMS.length,
      total_kernels: kernels.length,
      kernels_with_spills: kernels.filter((k) => k.spillStoreBytes > 0 || k.spillLoadBytes > 0).length,
      kernels_with_stack_frame: kernels.filter((k) => k.stackFrameBytes > 0).length,
      verbose_sass_diffs: verboseDiffs.length,
      lineinfo_sass_diffs: compareLineinfo ? lineinfoDiffs.length : null,
    },
    kernels,
  };

  writeFileSync(join(outDir, "report.json"), JSON.stringify(report, null, 2) + "\n");

  const mdLines: string[] = [
    "# SM103a Static Kernel Resource & SASS Audit",
    "",
    `- **Generated**: \`${report.generated_at_iso}\``,
    `- **Git SHA**: \`${gitSha}\` (dirty=\`${gitDirty}\`)`,
    `- **GPU Execution**: \`NONE\` (CPU-only \`nvcc\` + \`cuobjdump\` static audit)`,
    `- **Kernels Audited**: \`${kernels.length}\` across \`${CU_STEMS.length}\` TUs (\`sm_103a\`)`,
    `- **Baseline vs \`-Xptxas=-v\` SASS diffs**: \`${verboseDiffs.length} / ${kernels.length}\``,
    `- **Baseline vs \`-lineinfo\` SASS diffs**: \`${compareLineinfo ? `${lineinfoDiffs.length} / ${kernels.length}` : "not run"}\``,
    `- **Kernels with static register spills**: \`${report.summary.kernels_with_spills}\``,
    `- **Kernels with static local stack frame**: \`${report.summary.kernels_with_stack_frame}\``,
    "",
    "## Caveats",
    ...report.caveats.map((c) => `- ${c}`),
    "",
    "## Top Kernels (by spill, stack, registers, SASS insts)",
    "",
    "| TU | Regs | Stack B | Spill S/L B | Smem B | Insts | LDL/STL | LDS/LDS128 | BAR | MMA | F2FP.E2M1 | SHF/LOP3/PRMT | Kernel |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
  ];

  for (const k of kernels.slice(0, 35)) {
    mdLines.push(
      `| \`${k.tu}\` | ${k.regs} | ${k.stackFrameBytes} | ${k.spillStoreBytes}/${k.spillLoadBytes} | ${k.smemBytes} | ${k.insts} | ${k.ldl}/${k.stl} | ${k.lds}/${k.lds128} | ${k.bar} | ${k.mma} | ${k.f2fpE2m1} | ${k.shf}/${k.lop3}/${k.prmt} | \`${k.name}\` |`,
    );
  }
  mdLines.push("");
  writeFileSync(join(outDir, "report.md"), mdLines.join("\n"));

  console.log(
    `SM103a static audit complete: ${kernels.length} kernels, ${report.summary.kernels_with_spills} with spills, ` +
      `${report.summary.kernels_with_stack_frame} with stack frame, ` +
      `lineinfo SASS diffs=${compareLineinfo ? lineinfoDiffs.length : "skipped"}. Output: ${outDir}`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
