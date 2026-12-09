//! Build the CUDA 12.4 kernel archive for the fixed RTX 3090 rig.

use std::env;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

#[expect(
    clippy::print_stderr,
    reason = "build script forwards nvcc diagnostics to cargo before failing"
)]
fn main() {
    let cuda_home = env::var_os("CUDA_HOME").map_or_else(|| PathBuf::from("/usr"), PathBuf::from);
    let nvcc = cuda_home.join("bin/nvcc");
    let cuda_inc = cuda_home.join("include");
    let mut cuda_lib = cuda_home.join("lib/x86_64-linux-gnu");
    if !cuda_lib.join("libcudart.so").is_file() {
        cuda_lib = cuda_home.join("lib64");
    }
    assert!(
        nvcc.is_file(),
        "CUDA compiler missing at {}",
        nvcc.display()
    );
    assert!(
        cuda_lib.join("libcudart.so").is_file(),
        "CUDA runtime library missing at {}",
        cuda_lib.display()
    );
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    let cu_files = [
        "csrc/ds_norm_rope.cu",
        "csrc/ds_quant_gemm.cu",
        "csrc/ds_attention.cu",
        "csrc/ds_moe.cu",
        "csrc/ds_cublaslt.cu",
        "csrc/ds_megakernel.cu",
        "csrc/ds_vision.cu",
        "csrc/ds_gguf_gemm.cu",
        "csrc/ds_dfly2.cu",
    ];

    println!("cargo:rerun-if-changed=csrc/ds_kernels.h");
    println!("cargo:rerun-if-changed=csrc/ds_common.cuh");
    println!("cargo:rerun-if-changed=csrc/ds_gguf_tables.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    for f in &cu_files {
        println!("cargo:rerun-if-changed={f}");
    }

    let mut objs = Vec::new();
    let mut ptxas_report = String::new();
    for f in &cu_files {
        let stem = PathBuf::from(f)
            .file_stem()
            .expect("CUDA source path has a file stem")
            .to_string_lossy()
            .to_string();
        let obj = out_dir.join(format!("{stem}.o"));
        let output = Command::new(&nvcc)
            .args(["-c", f, "-o"])
            .arg(&obj)
            .args([
                "-gencode=arch=compute_86,code=sm_86",
                "-O3",
                "--use_fast_math",
                "-Xptxas=-v",
                "-std=c++20",
                "-Xcompiler",
                "-fPIC,-O3,-march=znver2",
                "-I",
                "csrc",
                "-I",
            ])
            .arg(&cuda_inc)
            .output()
            .expect("failed to invoke nvcc");
        if !output.status.success() {
            eprintln!("{}", String::from_utf8_lossy(&output.stderr));
            panic!("nvcc failed compiling {f}");
        }
        // Writing to a `String` cannot fail.
        let _ = writeln!(ptxas_report, "=== {f} ===");
        ptxas_report.push_str(&String::from_utf8_lossy(&output.stderr));
        objs.push(obj);
    }
    std::fs::write(out_dir.join("ptxas_sm86.log"), &ptxas_report)
        .expect("write CUDA ptxas build report");
    std::fs::write("/tmp/ds_ptxas_sm86.log", &ptxas_report)
        .expect("write CUDA ptxas report to /tmp");

    let lib_path = out_dir.join("libds_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &objs {
        ar.arg(obj);
    }
    let ar_status = ar.status().expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed building libds_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=ds_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
