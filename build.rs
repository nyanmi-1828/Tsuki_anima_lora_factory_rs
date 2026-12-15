use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_windows_cuda_root() -> Option<PathBuf> {
    if let Ok(cuda) = env::var("CUDA_PATH") {
        let p = PathBuf::from(cuda);
        if p.join("bin").join("nvcc.exe").exists() {
            return Some(p);
        }
    }
    let mut roots = vec![PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")];
    if let Ok(lad) = env::var("LOCALAPPDATA") {
        roots.push(PathBuf::from(lad).join("CUDA"));
    }
    for root in roots {
        if let Ok(rd) = std::fs::read_dir(&root) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                if d.join("bin").join("nvcc.exe").exists() {
                    return Some(d);
                }
            }
        }
    }
    None
}

struct MsvcToolchain {
    bin_dir: PathBuf,
    include_dir: PathBuf,
    lib_dir: PathBuf,
}

fn find_windows_msvc() -> Option<MsvcToolchain> {
    // Prefer VS 2022 toolchains (better nvcc compatibility), then fall back to VS 18.
    let vs_roots = [
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC",
    ];
    for root in vs_roots {
        if let Ok(rd) = std::fs::read_dir(root) {
            let mut vers: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            vers.sort();
            vers.reverse();
            for v in vers {
                let bin_dir = v.join("bin").join("Hostx64").join("x64");
                if bin_dir.join("cl.exe").exists() && bin_dir.join("lib.exe").exists() {
                    return Some(MsvcToolchain {
                        bin_dir,
                        include_dir: v.join("include"),
                        lib_dir: v.join("lib").join("x64"),
                    });
                }
            }
        }
    }
    None
}

fn find_windows_sdk_includes() -> Vec<PathBuf> {
    let base = Path::new(r"C:\Program Files (x86)\Windows Kits\10\Include");
    let Ok(rd) = std::fs::read_dir(base) else {
        return Vec::new();
    };
    let mut vers: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    vers.sort();
    vers.reverse();
    for v in vers {
        let ucrt = v.join("ucrt");
        let um = v.join("um");
        let shared = v.join("shared");
        if ucrt.exists() && um.exists() && shared.exists() {
            return vec![ucrt, um, shared];
        }
    }
    Vec::new()
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/tsuki_cuda.cu");
    println!("cargo:rerun-if-env-changed=TSUKI_CUDA_ARCH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let arch_spec = env::var("TSUKI_CUDA_ARCH").unwrap_or_else(|_| {
        if cfg!(target_arch = "aarch64") {
            "sm_121".to_string()
        } else {
            "sm_80,sm_86,sm_89".to_string()
        }
    });

    let (nvcc, cuda_root_win) = if cfg!(windows) {
        let root = find_windows_cuda_root()
            .expect("Could not find CUDA Toolkit on Windows (install CUDA or set CUDA_PATH)");
        let n = root.join("bin").join("nvcc.exe");
        (n, Some(root))
    } else {
        let n = env::var("NVCC")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                env::var("CUDA_HOME")
                    .ok()
                    .map(|p| PathBuf::from(p).join("bin").join("nvcc"))
                    .filter(|p| p.exists())
            })
            .or_else(|| {
                env::var("CUDA_PATH")
                    .ok()
                    .map(|p| PathBuf::from(p).join("bin").join("nvcc"))
                    .filter(|p| p.exists())
            })
            .or_else(|| {
                let p = PathBuf::from("/usr/local/cuda/bin/nvcc");
                p.exists().then_some(p)
            })
            .unwrap_or_else(|| PathBuf::from("nvcc"));
        (n, None)
    };

    let obj = out_dir.join(if cfg!(windows) { "tsuki_cuda.obj" } else { "tsuki_cuda.o" });
    let lib = out_dir.join(if cfg!(windows) { "tsuki_cuda.lib" } else { "libtsuki_cuda.a" });

    let mut cmd = Command::new(&nvcc);
    cmd.args(["-O3", "-std=c++17"]);

    let archs: Vec<&str> = arch_spec
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    for (idx, a) in archs.iter().enumerate() {
        let num = a.strip_prefix("sm_").unwrap_or(a);
        if idx + 1 == archs.len() {
            cmd.arg("-gencode")
                .arg(format!("arch=compute_{num},code=[sm_{num},compute_{num}]"));
        } else {
            cmd.arg("-gencode")
                .arg(format!("arch=compute_{num},code=sm_{num}"));
        }
    }

    let mut msvc_tool: Option<MsvcToolchain> = None;
    if cfg!(windows) {
        if let Some(root) = &cuda_root_win {
            let cuda_inc = root.join("include");
            if cuda_inc.exists() {
                cmd.arg(format!("-I{}", cuda_inc.display()));
            }
        }
        let msvc = find_windows_msvc().expect("Could not find MSVC cl.exe / lib.exe");
        cmd.arg("-ccbin").arg(&msvc.bin_dir);
        cmd.arg("-allow-unsupported-compiler");

        let mut include_paths: Vec<PathBuf> = vec![msvc.include_dir.clone()];
        include_paths.extend(find_windows_sdk_includes());
        if let Ok(existing) = env::var("INCLUDE") {
            for p in existing.split(';').filter(|s| !s.trim().is_empty()) {
                include_paths.push(PathBuf::from(p));
            }
        }
        let joined_inc = env::join_paths(include_paths).expect("failed to join INCLUDE paths");
        cmd.env("INCLUDE", joined_inc);

        let mut path_entries: Vec<PathBuf> = vec![msvc.bin_dir.clone()];
        if let Ok(existing) = env::var("PATH") {
            path_entries.extend(env::split_paths(&existing));
        }
        let joined_path = env::join_paths(path_entries).expect("failed to join PATH entries");
        cmd.env("PATH", joined_path);

        msvc_tool = Some(msvc);
    } else {
        cmd.args(["-Xcompiler", "-fPIC"]);
    }

    cmd.args(["-c", "kernels/tsuki_cuda.cu", "-o"]).arg(&obj);

    let st = cmd.status().expect("failed to invoke nvcc");
    assert!(st.success(), "nvcc compilation failed for kernels/tsuki_cuda.cu");

    if cfg!(windows) {
        let lib_exe = msvc_tool
            .as_ref()
            .map(|m| m.bin_dir.join("lib.exe"))
            .unwrap_or_else(|| PathBuf::from("lib.exe"));
        let mut lib_cmd = Command::new(&lib_exe);
        lib_cmd
            .arg(format!("/OUT:{}", lib.display()))
            .arg(&obj);
        if let Some(msvc) = &msvc_tool {
            let mut path_entries: Vec<PathBuf> = vec![msvc.bin_dir.clone()];
            if let Ok(existing) = env::var("PATH") {
                path_entries.extend(env::split_paths(&existing));
            }
            if let Ok(joined) = env::join_paths(path_entries) {
                lib_cmd.env("PATH", joined);
            }
            if msvc.lib_dir.exists() {
                lib_cmd.env("LIB", &msvc.lib_dir);
            }
        }
        let st2 = lib_cmd.status().expect("failed to run lib.exe");
        assert!(st2.success(), "lib.exe failed to archive tsuki_cuda.lib");
    } else {
        let st2 = Command::new("ar")
            .args(["rcs"])
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("failed to run ar");
        assert!(st2.success(), "ar failed to archive libtsuki_cuda.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tsuki_cuda");

    if let Some(root) = cuda_root_win {
        let lib_dir = root.join("lib").join("x64");
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
    } else {
        for var in ["CUDA_HOME", "CUDA_PATH"] {
            if let Ok(root) = env::var(var) {
                let lib64 = Path::new(&root).join("lib64");
                if lib64.exists() {
                    println!("cargo:rustc-link-search=native={}", lib64.display());
                }
            }
        }
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=stdc++");
    }
}
