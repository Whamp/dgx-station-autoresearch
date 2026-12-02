#!/usr/bin/env node
/**
 * CPU-only SM86 static compiler resource & SASS audit for crates/ds-cuda/csrc.
 *
 * Performs ZERO GPU allocations, kernel launches, or profiling.
 * Targets the server60 build flags and compares:
 *   1. baseline (without diagnostic flags)
 *   2. verbose  (+ -Xptxas=-v)
 *   3. lineinfo (+ -Xptxas=-v -lineinfo, unless --no-lineinfo is set)
 *
 * Usage:
 *   node scripts/sm86_static_audit.ts --out-dir <new-dir> [--work-dir <tmp>] [--no-lineinfo]
 */

import { createHash } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const CUDA_BIN = "/usr/bin";
const NVCC = join(CUDA_BIN, "nvcc");
const CUOBJDUMP = join(CUDA_BIN, "cuobjdump");
const CUDA_INC = "/usr/include";

// Must stay aligned with crates/ds-cuda/build.rs
const CU_STEMS = [
  "ds_norm_rope",
  "ds_quant_gemm",
  "ds_attention",
  "ds_moe",
  "ds_cublaslt",
  "ds_megakernel",
  "ds_vision",
  "ds_gguf_gemm",
] as const;

const COMMON_HEADERS = [
  "crates/ds-cuda/csrc/ds_kernels.h",
  "crates/ds-cuda/csrc/ds_common.cuh",
  "crates/ds-cuda/csrc/ds_gguf_tables.cuh",
] as const;

const SM86_NVCC_FLAGS = [
  "-gencode=arch=compute_86,code=sm_86",
  "-O3",
  "--use_fast_math",
  "-std=c++20",
  "-Xcompiler",
  "-fPIC,-O3,-march=znver2",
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
  cumulativeStackBytes: number;
  stackFrameBytes: number;
  spillStoreBytes: number;
  spillLoadBytes: number;
  cmem: string;
}

interface SassStats {
  name: string;
  insts: number;
  encodedWords: number;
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
  ldgsts: number;
  ldsm: number;
  copyBarrier: number;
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
  if (res.error) throw res.error;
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
      if (m[2] !== "sm_86") {
        throw new Error(`Expected sm_86 compiler resources for ${m[1]}, got ${m[2]}`);
      }
      cur = {
        name: m[1],
        arch: m[2],
        regs: 0,
        barriers: 0,
        smemBytes: 0,
        cumulativeStackBytes: 0,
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
    if (line.includes("Used ") && line.includes("registers")) {
      const regM = line.match(/Used (\d+) registers/);
      if (regM) cur.regs = Number(regM[1]);
      const barM = line.match(/used (\d+) barriers/);
      if (barM) cur.barriers = Number(barM[1]);
      const cumM = line.match(/(\d+) bytes cumulative stack size/);
      if (cumM) cur.cumulativeStackBytes = Number(cumM[1]);
      const smemM = line.match(/(\d+) bytes smem/);
      if (smemM) cur.smemBytes = Number(smemM[1]);
      const cmemParts = [...line.matchAll(/(\d+ bytes cmem\[\d+\])/g)].map((x) => x[1]);
      if (cmemParts.length > 0) cur.cmem = cmemParts.join(", ");
    }
  }
  return kernels;
}

function parseSass(txt: string): Record<string, SassStats> {
  const funcs: Record<string, SassStats> = {};
  let cur: SassStats | null = null;
  let curEncodedWords: string[] = [];
  let expectHighWord = false;

  const finalize = () => {
    if (cur) {
      if (expectHighWord || cur.insts === 0 || curEncodedWords.length !== cur.insts * 2) {
        throw new Error(
          `Incomplete SASS parse for ${cur.name}: insts=${cur.insts}, encodedWords=${curEncodedWords.length}, expectHighWord=${expectHighWord}`,
        );
      }
      cur.encodedWords = curEncodedWords.length;
      cur.sassSha256 = sha256Text(curEncodedWords.join("\n"));
    }
  };

  for (const line of txt.split("\n")) {
    const fm = line.match(/Function\s*:\s*(\S+)/);
    if (fm) {
      finalize();
      cur = {
        name: fm[1],
        insts: 0,
        encodedWords: 0,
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
        ldgsts: 0,
        ldsm: 0,
        copyBarrier: 0,
        hfma2: 0,
        shf: 0,
        lop3: 0,
        prmt: 0,
        bra: 0,
        sassSha256: "",
      };
      curEncodedWords = [];
      expectHighWord = false;
      funcs[fm[1]] = cur;
      continue;
    }
    if (!cur) continue;
    // Instruction line: /*addr*/ OP ... ; /* 0x... */
    if (/^\s*\/\*[0-9a-f]+\*\//.test(line)) {
      const im = line.match(/^\s*\/\*[0-9a-f]+\*\/\s+(.*?)\s*;\s*\/\*\s*(0x[0-9a-fA-F]{16})\s*\*\/\s*$/);
      if (!im) {
        throw new Error(`Malformed SASS instruction line in ${cur.name}: ${line.trim()}`);
      }
      if (expectHighWord) {
        throw new Error(`Malformed SASS in ${cur.name}: encountered instruction before high control word`);
      }
      const raw = im[1].trim();
      curEncodedWords.push(im[2].toLowerCase());
      expectHighWord = true;
      const op = raw.replace(/^@!?U?P\d+\s+/, "").trim();
      cur.insts++;
      if (/^LDL(\b|\.)/.test(op)) cur.ldl++;
      else if (/^STL(\b|\.)/.test(op)) cur.stl++;
      else if (/^LDGSTS(\b|\.)/.test(op)) cur.ldgsts++;
      else if (/^LDG(\b|\.)/.test(op)) cur.ldg++;
      else if (/^STG(\b|\.)/.test(op)) cur.stg++;
      else if (/^LDS\.128\b/.test(op)) cur.lds128++;
      else if (/^LDS(\b|\.)/.test(op)) cur.lds++;
      else if (/^STS(\b|\.)/.test(op)) cur.sts++;
      else if (/^(BAR|BSYNC|MEMBAR|FENCE|SYNCS)\b/.test(op)) cur.bar++;
      else if (/^SHFL\b/.test(op)) cur.shfl++;
      else if (/^MUFU\b/.test(op)) cur.mufu++;
      else if (/^(HMMA|IMMA|DMMA|BMMA)\b/.test(op)) cur.mma++;
      else if (/^LDSM\b/.test(op)) cur.ldsm++;
      else if (/^(LDGDEPBAR|DEPBAR)\b/.test(op)) cur.copyBarrier++;
      else if (/^HFMA2\b/.test(op)) cur.hfma2++;
      else if (op.startsWith("SHF.")) cur.shf++;
      else if (/^LOP3\b/.test(op)) cur.lop3++;
      else if (/^PRMT\b/.test(op)) cur.prmt++;
      else if (/^BRA\b/.test(op)) cur.bra++;
      continue;
    }
    // Continuation line with high 64-bit scheduling/control word: /* 0x... */
    if (/^\s*\/\*\s*0x/.test(line)) {
      const cm = line.match(/^\s*\/\*\s*(0x[0-9a-fA-F]{16})\s*\*\/\s*$/);
      if (!cm) {
        throw new Error(`Malformed SASS control word in ${cur.name}: ${line.trim()}`);
      }
      if (!expectHighWord) {
        throw new Error(`Malformed SASS in ${cur.name}: unexpected high control word without preceding instruction`);
      }
      curEncodedWords.push(cm[1].toLowerCase());
      expectHighWord = false;
    }
  }
  finalize();
  return funcs;
}

function parseArgs(argv: string[]) {
  let outDir = "";
  let workDir = "target/sm86-audit-work";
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

  // Capture git provenance and compiler/source metadata BEFORE creating any output files
  const gitSha = runCmdSync("git", ["rev-parse", "HEAD"]);
  const gitStatus = runCmdSync("git", ["status", "--porcelain"]);
  const gitDirty = gitStatus.length > 0;
  const gitDiffDsCuda = gitDirty ? runCmdSync("git", ["diff", "HEAD", "--", "crates/ds-cuda/"]) : "";

  const compilerVersions = {
    nvcc: runCmdSync(NVCC, ["--version"]),
    ptxas: runCmdSync(join(CUDA_BIN, "ptxas"), ["--version"]),
    cuobjdump: runCmdSync(CUOBJDUMP, ["--version"]),
    nvdisasm: runCmdSync(join(CUDA_BIN, "nvdisasm"), ["--version"]),
  };

  const sourceHashes: Record<string, string> = {};
  for (const h of COMMON_HEADERS) sourceHashes[h] = sha256File(h);
  for (const stem of CU_STEMS) {
    const p = `crates/ds-cuda/csrc/${stem}.cu`;
    sourceHashes[p] = sha256File(p);
  }
  sourceHashes["crates/ds-cuda/build.rs"] = sha256File("crates/ds-cuda/build.rs");

  // Strict atomic no-clobber: refuse existing non-empty outDir and claim raw/ non-recursively
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    throw new Error(`Refusing to clobber existing non-empty --out-dir: ${outDir}`);
  }
  mkdirSync(outDir, { recursive: true });
  mkdirSync(join(outDir, "raw"));

  writeFileSync(
    join(outDir, "raw", "compiler_versions.txt"),
    Object.entries(compilerVersions)
      .map(([k, v]) => `=== ${k} ===\n${v}\n`)
      .join("\n"),
  );
  if (gitDirty) {
    writeFileSync(join(outDir, "raw", "git_diff_ds_cuda.patch"), gitDiffDsCuda + (gitDiffDsCuda ? "\n" : ""));
  }

  mkdirSync(workDir, { recursive: true });
  const runWorkDir = mkdtempSync(join(workDir, "run-"));
  const baseDir = join(runWorkDir, "baseline");
  const verbDir = join(runWorkDir, "verbose");
  const liDir = join(runWorkDir, "lineinfo");

  const objectHashes: Record<string, { baselineObj: string; verboseObj: string; lineinfoObj?: string }> = {};
  const kernels: Array<
    PtxasKernel &
      SassStats & {
        tu: string;
        verboseSassSha256: string;
        verboseSassMatch: boolean;
        lineinfoSassSha256?: string;
        lineinfoSassMatch?: boolean;
      }
  > = [];
  const verboseDiffs: string[] = [];
  const lineinfoDiffs: string[] = [];
  const warnings: Record<string, string> = {};

  try {
    mkdirSync(baseDir, { recursive: true });
    mkdirSync(verbDir, { recursive: true });
    if (compareLineinfo) mkdirSync(liDir, { recursive: true });

    // Settle every CPU-only compiler process before cleaning up its work directory.
    const compileTasks: Promise<void>[] = [];
    for (const stem of CU_STEMS) {
      const src = `crates/ds-cuda/csrc/${stem}.cu`;
      compileTasks.push(
        runAsync(NVCC, ["-c", src, "-o", join(baseDir, `${stem}.o`), ...SM86_NVCC_FLAGS]).then((r) => {
          if (r.code !== 0) throw new Error(`nvcc baseline failed for ${stem}:\n${r.stderr}`);
          if (r.stderr.trim()) warnings[stem] = r.stderr.trim();
        }),
      );
      compileTasks.push(
        runAsync(NVCC, ["-c", src, "-o", join(verbDir, `${stem}.o`), ...SM86_NVCC_FLAGS, "-Xptxas=-v"]).then(
          (r) => {
            if (r.code !== 0) throw new Error(`nvcc -Xptxas=-v failed for ${stem}:\n${r.stderr}`);
            writeFileSync(join(outDir, "raw", `${stem}.ptxas.log`), r.stderr);
          },
        ),
      );
      if (compareLineinfo) {
        compileTasks.push(
          runAsync(NVCC, [
            "-c",
            src,
            "-o",
            join(liDir, `${stem}.o`),
            ...SM86_NVCC_FLAGS,
            "-Xptxas=-v",
            "-lineinfo",
          ]).then((r) => {
            if (r.code !== 0) throw new Error(`nvcc -lineinfo failed for ${stem}:\n${r.stderr}`);
            writeFileSync(join(outDir, "raw", `${stem}.lineinfo.ptxas.log`), r.stderr);
          }),
        );
      }
    }
    const settled = await Promise.allSettled(compileTasks);
    const rejected = settled.filter((s): s is PromiseRejectedResult => s.status === "rejected");
    if (rejected.length > 0) {
      throw rejected[0].reason;
    }

    const ptxasLog = CU_STEMS.map((stem) => {
      const log = readFileSync(join(outDir, "raw", `${stem}.ptxas.log`), "utf8");
      return `=== ${stem}.cu ===\n${log}`;
    }).join("\n");
    writeFileSync(join(outDir, "ptxas_sm86.log"), ptxasLog);

    // Extract cuobjdump resource usage and full encoded SASS in parallel per TU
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
        if (pk.regs < 1 || pk.regs > 255) {
          throw new Error(`Invalid sm_86 register count for ${pk.name} in ${stem}: ${pk.regs}`);
        }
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
          verboseSassSha256: vs.sassSha256,
          verboseSassMatch,
          ...(compareLineinfo ? { lineinfoSassSha256: ls?.sassSha256, lineinfoSassMatch } : {}),
        });
      }
    }
  } finally {
    rmSync(runWorkDir, { recursive: true });
  }

  kernels.sort(
    (a, b) =>
      b.spillStoreBytes + b.spillLoadBytes - (a.spillStoreBytes + a.spillLoadBytes) ||
      b.stackFrameBytes - a.stackFrameBytes ||
      b.regs - a.regs ||
      b.insts - a.insts,
  );

  if (kernels.length === 0) {
    throw new Error("No sm_86 kernels found in ptxas output");
  }
  const report = {
    schema_version: 2,
    architecture: "sm_86",
    register_file_per_sm: 65_536,
    max_registers_per_thread: 255,
    generated_at_iso: new Date().toISOString(),
    gpu_execution: "NONE (CPU-only nvcc + cuobjdump static audit)",
    caveats: [
      "A static stack frame reports allocation size. Profile dynamic local-memory traffic separately.",
      "Occupancy and stalls require hardware measurements alongside static register and spill counts.",
      "Object hashes include host ELF metadata. Compare GPU code generation using SASS hashes that cover each full 128-bit encoding.",
    ],
    revision: { git_sha: gitSha, git_dirty: gitDirty },
    nvcc_flags: SM86_NVCC_FLAGS,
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
    "# SM86 Static Kernel Resource & SASS Audit",
    "",
    `- **Generated**: \`${report.generated_at_iso}\``,
    `- **Git SHA**: \`${gitSha}\` (dirty=\`${gitDirty}\`)`,
    `- **GPU Execution**: \`NONE\` (CPU-only \`nvcc\` + \`cuobjdump\` static audit)`,
    `- **Kernels Audited**: \`${kernels.length}\` across \`${CU_STEMS.length}\` TUs (\`sm_86\`)`,
    `- **Baseline vs \`-Xptxas=-v\` SASS diffs**: \`${verboseDiffs.length} / ${kernels.length}\``,
    `- **Baseline vs \`-lineinfo\` SASS diffs**: \`${compareLineinfo ? `${lineinfoDiffs.length} / ${kernels.length}` : "not run"}\``,
    `- **Kernels with static register spills**: \`${report.summary.kernels_with_spills}\``,
    `- **Kernels with static local stack frame**: \`${report.summary.kernels_with_stack_frame}\``,
    "",
    "The SM86 register file holds 65,536 32-bit registers. Each thread can use at most 255.",
    "Estimate residency using the actual block size, register allocation granularity, and shared memory.",
    "",
    "## Caveats",
    ...report.caveats.map((c) => `- ${c}`),
    "",
    "## Top Kernels (by spill, stack, registers, SASS insts)",
    "",
    "| TU | Regs | Stack B | Spill S/L B | Smem B | Insts | LDL/STL | LDS/LDS128 | BAR | MMA | LDSM | LDGSTS / copy barriers | SHF/LOP3/PRMT | Kernel |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
  ];

  for (const k of kernels.slice(0, 35)) {
    mdLines.push(
      `| \`${k.tu}\` | ${k.regs} | ${k.stackFrameBytes} | ${k.spillStoreBytes}/${k.spillLoadBytes} | ${k.smemBytes} | ${k.insts} | ${k.ldl}/${k.stl} | ${k.lds}/${k.lds128} | ${k.bar} | ${k.mma} | ${k.ldsm} | ${k.ldgsts}/${k.copyBarrier} | ${k.shf}/${k.lop3}/${k.prmt} | \`${k.name}\` |`,
    );
  }
  mdLines.push("");
  writeFileSync(join(outDir, "report.md"), mdLines.join("\n"));

  console.log(
    `SM86 static audit complete: ${kernels.length} kernels, ${report.summary.kernels_with_spills} with spills, ` +
      `${report.summary.kernels_with_stack_frame} with stack frame, ` +
      `lineinfo SASS diffs=${compareLineinfo ? lineinfoDiffs.length : "skipped"}. Output: ${outDir}`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
