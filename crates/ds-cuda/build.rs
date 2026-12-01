use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_inc = PathBuf::from(&cuda_home).join("include");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    let cu_files = [
        "csrc/ds_norm_rope.cu",
        "csrc/ds_quant_gemm.cu",
        "csrc/ds_attention.cu",
        "csrc/ds_moe.cu",
        "csrc/ds_cublaslt.cu",
        "csrc/ds_megakernel.cu",
        "csrc/ds_vision.cu",
    ];

    println!("cargo:rerun-if-changed=csrc/ds_kernels.h");
    println!("cargo:rerun-if-changed=csrc/ds_common.cuh");
    for f in &cu_files {
        println!("cargo:rerun-if-changed={f}");
    }

    let mut objs = Vec::new();
    let mut ptxas_report = String::new();
    for f in &cu_files {
        let stem = PathBuf::from(f)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let obj = out_dir.join(format!("{stem}.o"));
        let output = Command::new(&nvcc)
            .args([
                "-c",
                f,
                "-o",
                obj.to_str().unwrap(),
                "-gencode=arch=compute_103a,code=sm_103a",
                "-O3",
                "--use_fast_math",
                "-Xptxas=-v",
                "-std=c++20",
                "-Xcompiler",
                "-fPIC,-O3,-mcpu=neoverse-v2",
                "-I",
                "csrc",
                "-I",
                cuda_inc.to_str().unwrap(),
            ])
            .output()
            .expect("failed to invoke nvcc");
        if !output.status.success() {
            eprintln!("{}", String::from_utf8_lossy(&output.stderr));
            panic!("nvcc failed compiling {f}");
        }
        ptxas_report.push_str(&format!("=== {f} ===\n"));
        ptxas_report.push_str(&String::from_utf8_lossy(&output.stderr));
        objs.push(obj);
    }
    let _ = std::fs::write(out_dir.join("ptxas_sm103.log"), &ptxas_report);
    let _ = std::fs::write("/tmp/ds_ptxas_sm103.log", &ptxas_report);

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
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
