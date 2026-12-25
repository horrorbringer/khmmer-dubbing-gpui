use std::ffi::{OsStr, OsString};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::models::{EnvStatus, SetupEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const ENV_PACKAGE_CHECK_CODE: &str = "import ctypes, importlib.util, json, sys\npkgs=['faster_whisper','ctranslate2','deep_translator','edge_tts','gtts','httpx','torch','transformers','sentencepiece','audioread','audio_separator']\nmissing=[p for p in pkgs if importlib.util.find_spec(p) is None]\nct2_cuda=False\ntry:\n from pipeline.device import get_ctranslate2_cuda_count\n ct2_cuda=get_ctranslate2_cuda_count()>0\nexcept Exception:\n try:\n  import ctranslate2\n  ct2_cuda=ctranslate2.get_cuda_device_count()>0\n  if ct2_cuda and sys.platform=='win32':\n   try:\n    ctypes.WinDLL('cublas64_12.dll')\n   except OSError:\n    ct2_cuda=False\n except Exception:\n  pass\ntorch_cuda=False\nif not ct2_cuda:\n try:\n  import torch\n  torch_cuda=bool(torch.cuda.is_available())\n except Exception:\n  pass\nprint(json.dumps({'missing':missing,'cuda':ct2_cuda or torch_cuda}))";

const CORE_REQUIRED_PACKAGES: [&str; 5] = [
    "faster_whisper",
    "deep_translator",
    "edge_tts",
    "gtts",
    "httpx",
];

const REQ_STAMP_FILE: &str = ".khmer_dub_req_stamp";

pub fn app_local_data_dir() -> Option<PathBuf> {
    dirs::data_local_dir().map(|d| d.join("khmer-dub-studio"))
}

pub fn user_runtime_dir() -> Option<PathBuf> {
    app_local_data_dir().map(|d| d.join("runtime"))
}

pub fn cleanup_stale_update_backup() {
    #[cfg(target_os = "windows")]
    if let Ok(exe) = std::env::current_exe() {
        let mut old_name = exe.as_os_str().to_os_string();
        old_name.push(".old");
        let old_path = PathBuf::from(old_name);
        if old_path.is_file() {
            let _ = std::fs::remove_file(old_path);
        }
        if let Some(exe_dir) = exe.parent() {
            let dirs = [
                exe_dir.to_path_buf(),
                exe_dir.join("lib").join("gstreamer-1.0"),
                exe_dir.join("lib").join("gio").join("modules"),
                exe_dir.join("libexec").join("gstreamer-1.0"),
            ];
            for dir in dirs {
                if let Ok(entries) = std::fs::read_dir(&dir) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        if path.is_file()
                            && path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .map(|n| n.ends_with(".old"))
                                .unwrap_or(false)
                        {
                            let _ = std::fs::remove_file(path);
                        }
                    }
                }
            }
        }
    }
}

pub fn current_platform_tag() -> &'static str {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        "linux-x86_64"
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "linux-arm64"
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "macos-arm64"
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "macos-x86_64"
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "windows-x86_64"
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        "windows-arm64"
    }
    #[cfg(not(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "aarch64"),
    )))]
    {
        "linux-x86_64"
    }
}

pub fn find_project_root() -> Result<PathBuf, String> {
    if let Ok(override_root) = std::env::var("KHMER_DUBBING_ROOT") {
        let candidate = PathBuf::from(override_root);
        if candidate.join("pipeline").join("run_all.py").is_file() {
            return Ok(candidate);
        }
    }

    let mut search_bases = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            search_bases.push(parent.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        search_bases.push(cwd);
    }

    for base in search_bases {
        let mut cursor: Option<&Path> = Some(base.as_path());
        for _ in 0..6 {
            let Some(dir) = cursor else { break };
            if dir.join("pipeline").join("run_all.py").is_file() {
                return Ok(dir.to_path_buf());
            }
            cursor = dir.parent();
        }
    }

    Err("Could not locate project root containing pipeline/run_all.py".to_string())
}

pub fn bundled_python_path(base_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        base_dir.join("runtime").join("python").join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        let py3 = base_dir
            .join("runtime")
            .join("python")
            .join("bin")
            .join("python3");
        if py3.is_file() {
            py3
        } else {
            base_dir
                .join("runtime")
                .join("python")
                .join("bin")
                .join("python")
        }
    }
}

pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        venv_dir.join("bin").join("python")
    }
}

pub fn find_uv_executable(project_root: &Path) -> Option<String> {
    #[cfg(target_os = "windows")]
    const UV_BIN: &str = "uv.exe";
    #[cfg(not(target_os = "windows"))]
    const UV_BIN: &str = "uv";

    let mut candidates = vec![project_root.join("runtime").join("uv").join(UV_BIN)];
    if let Some(rt_dir) = user_runtime_dir() {
        candidates.push(rt_dir.join("uv").join(UV_BIN));
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".local").join("bin").join(UV_BIN));
        candidates.push(home.join(".cargo").join("bin").join(UV_BIN));
    }

    for cand in candidates {
        if cand.is_file() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }

    let mut cmd = Command::new(UV_BIN);
    cmd.arg("--version");
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    if cmd.output().map(|o| o.status.success()).unwrap_or(false) {
        return Some(UV_BIN.to_string());
    }
    None
}

pub fn find_python_executable(project_root: &Path) -> String {
    if let Ok(override_py) = std::env::var("KHMER_DUBBING_PYTHON") {
        if !override_py.trim().is_empty() {
            return override_py;
        }
    }

    let root_bundled = bundled_python_path(project_root);
    if root_bundled.is_file() {
        return root_bundled.to_string_lossy().into_owned();
    }

    let local_venv = venv_python_path(&project_root.join(".venv"));
    if local_venv.is_file() {
        return local_venv.to_string_lossy().into_owned();
    }

    if let Some(rt_dir) = user_runtime_dir() {
        let appdata_py = venv_python_path(&rt_dir.join(".venv"));
        if appdata_py.is_file() {
            return appdata_py.to_string_lossy().into_owned();
        }
    }

    // Convenience fallback: reuse sibling ../khmer-dubbing/.venv during dev
    if let Some(parent) = project_root.parent() {
        let sibling_venv = venv_python_path(&parent.join("khmer-dubbing").join(".venv"));
        if sibling_venv.is_file() {
            return sibling_venv.to_string_lossy().into_owned();
        }
    }

    #[cfg(target_os = "windows")]
    {
        "python".to_string()
    }
    #[cfg(not(target_os = "windows"))]
    {
        "python3".to_string()
    }
}

pub fn detect_runtime_mode(project_root: &Path, python_path: &str) -> String {
    let py = Path::new(python_path);
    if py == bundled_python_path(project_root) {
        return "bundled".to_string();
    }
    if let Some(rt_dir) = user_runtime_dir() {
        if py == venv_python_path(&rt_dir.join(".venv")) {
            return "appdata".to_string();
        }
    }
    if py == venv_python_path(&project_root.join(".venv")) {
        return "venv".to_string();
    }
    if let Some(parent) = project_root.parent() {
        if py == venv_python_path(&parent.join("khmer-dubbing").join(".venv")) {
            return "venv".to_string();
        }
    }
    "system".to_string()
}

pub fn find_ffmpeg_dir(project_root: &Path) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    const FFMPEG_BIN: &str = "ffmpeg.exe";
    #[cfg(not(target_os = "windows"))]
    const FFMPEG_BIN: &str = "ffmpeg";

    let root_bin = project_root.join("runtime").join("ffmpeg").join("bin");
    if root_bin.join(FFMPEG_BIN).is_file() {
        return Some(root_bin);
    }
    if let Some(rt_dir) = user_runtime_dir() {
        let appdata_bin = rt_dir.join("ffmpeg").join("bin");
        if appdata_bin.join(FFMPEG_BIN).is_file() {
            return Some(appdata_bin);
        }
    }
    #[cfg(target_os = "windows")]
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let winget_links = PathBuf::from(local_app_data)
            .join("Microsoft")
            .join("WinGet")
            .join("Links");
        if winget_links.join("ffmpeg.exe").is_file() {
            return Some(winget_links);
        }
    }
    None
}

pub fn build_augmented_path(extra_dir: Option<&Path>) -> OsString {
    let current = std::env::var_os("PATH").unwrap_or_default();
    let Some(dir) = extra_dir else {
        return current;
    };
    let mut paths = vec![dir.to_path_buf()];
    paths.extend(std::env::split_paths(&current));
    std::env::join_paths(paths).unwrap_or(current)
}

pub fn python_command(python: &str) -> Command {
    let mut cmd = Command::new(python);
    cmd.env_remove("PYTHONHOME").env_remove("PYTHONPATH");
    cmd
}

fn requirements_fingerprint(req_file: &Path) -> Option<String> {
    let bytes = std::fs::read(req_file).ok()?;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in &bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some(format!("{}:{hash:016x}", bytes.len()))
}

fn managed_venv_dir_from_python(python_path: &str) -> Option<PathBuf> {
    let py = Path::new(python_path);
    // .../venv/bin/python or .../venv/Scripts/python.exe -> parent.parent == venv
    let parent = py.parent()?;
    let name = parent.file_name()?.to_str()?;
    if name.eq_ignore_ascii_case("bin") || name.eq_ignore_ascii_case("Scripts") {
        return parent.parent().map(Path::to_path_buf);
    }
    None
}

pub fn requirements_sync_needed(project_root: &Path, python_path: &str, runtime_mode: &str) -> bool {
    if runtime_mode != "appdata" {
        return false;
    }
    let Some(venv_dir) = managed_venv_dir_from_python(python_path) else {
        return false;
    };
    let stamp_path = venv_dir.join(REQ_STAMP_FILE);
    let Ok(existing) = std::fs::read_to_string(&stamp_path) else {
        return false;
    };
    let Some(current) = requirements_fingerprint(&project_root.join("requirements.txt")) else {
        return false;
    };
    existing.trim() != current
}

fn detect_nvidia_gpu_name(augmented_path: &OsStr) -> String {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args(["--query-gpu=name", "--format=csv,noheader"])
        .env("PATH", augmented_path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    match cmd.output() {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    }
}

pub fn inspect_environment() -> EnvStatus {
    let root = find_project_root();
    let (pipeline_ok, project_root_str, python_path, runtime_mode, ffmpeg_dir) = match &root {
        Ok(dir) => {
            let py = find_python_executable(dir);
            let mode = detect_runtime_mode(dir, &py);
            let ff = find_ffmpeg_dir(dir);
            (true, dir.to_string_lossy().into_owned(), py, mode, ff)
        }
        Err(_) => (
            false,
            String::new(),
            "python3".to_string(),
            "system".to_string(),
            None,
        ),
    };

    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());
    let gpu_name = detect_nvidia_gpu_name(&augmented_path);

    let mut py_cmd = python_command(&python_path);
    py_cmd
        .arg("-c")
        .arg(ENV_PACKAGE_CHECK_CODE)
        .env("PATH", &augmented_path);
    if !project_root_str.is_empty() {
        py_cmd.env("PYTHONPATH", &project_root_str);
    }
    #[cfg(target_os = "windows")]
    py_cmd.creation_flags(CREATE_NO_WINDOW);

    let (python_found, missing_packages, cuda_ok) = match py_cmd.output() {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(stdout.trim()) {
                let missing = parsed
                    .get("missing")
                    .and_then(|v| serde_json::from_value::<Vec<String>>(v.clone()).ok())
                    .unwrap_or_default();
                let cuda = parsed.get("cuda").and_then(|v| v.as_bool()).unwrap_or(false);
                (true, missing, cuda)
            } else {
                (true, vec![], false)
            }
        }
        _ => (
            false,
            CORE_REQUIRED_PACKAGES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            false,
        ),
    };

    let python_ok = python_found
        && !missing_packages
            .iter()
            .any(|pkg| CORE_REQUIRED_PACKAGES.contains(&pkg.as_str()));

    let mut ff_cmd = Command::new("ffmpeg");
    ff_cmd.arg("-version").env("PATH", &augmented_path);
    #[cfg(target_os = "windows")]
    ff_cmd.creation_flags(CREATE_NO_WINDOW);
    let ffmpeg_ok = ff_cmd.output().map(|o| o.status.success()).unwrap_or(false);

    let mut fp_cmd = Command::new("ffprobe");
    fp_cmd.arg("-version").env("PATH", &augmented_path);
    #[cfg(target_os = "windows")]
    fp_cmd.creation_flags(CREATE_NO_WINDOW);
    let ffprobe_ok = fp_cmd.output().map(|o| o.status.success()).unwrap_or(false);

    let setup_hint = if !pipeline_ok {
        "Pipeline scripts folder was not found next to the app.".to_string()
    } else if !python_found {
        "Preparing standalone Python 3.12 runtime and dependencies automatically…".to_string()
    } else if !python_ok {
        format!(
            "Missing required Python packages: {}.",
            missing_packages.join(", ")
        )
    } else if !ffmpeg_ok || !ffprobe_ok {
        "FFmpeg / FFprobe not found — will be installed automatically into app runtime.".to_string()
    } else if !missing_packages.is_empty() {
        format!(
            "Core pipeline ready. Optional packages not installed: {}.",
            missing_packages.join(", ")
        )
    } else if !gpu_name.is_empty() && !cuda_ok {
        format!(
            "Runtime ready on CPU. NVIDIA GPU ({gpu_name}) detected—enable CUDA acceleration for faster Whisper/NLLB/TTS."
        )
    } else if cuda_ok {
        format!(
            "All runtime dependencies ready with CUDA acceleration ({}).",
            if gpu_name.is_empty() {
                "NVIDIA GPU"
            } else {
                gpu_name.as_str()
            }
        )
    } else {
        "All core and optional runtime dependencies are ready.".to_string()
    };

    EnvStatus {
        python_ok,
        python_found,
        python_path,
        runtime_mode,
        ffmpeg_ok,
        ffprobe_ok,
        pipeline_ok,
        project_root: project_root_str,
        missing_packages,
        setup_hint,
        gpu_name,
        cuda_ok,
    }
}

fn run_logged_command_with_env<F>(
    on_event: &F,
    step: &str,
    program: &str,
    args: &[&str],
    cwd: Option<&Path>,
    extra_env: &[(&str, &str)],
) -> Result<(), String>
where
    F: Fn(SetupEvent),
{
    let mut cmd = Command::new(program);
    cmd.env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start '{program}': {e}"))?;

    let stderr = child.stderr.take();
    let err_handle = std::thread::spawn(move || -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(err_stream) = stderr {
            for line in BufReader::new(err_stream).lines().map_while(Result::ok) {
                lines.push(line);
            }
        }
        lines
    });

    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                on_event(SetupEvent {
                    step: step.to_string(),
                    message: trimmed.to_string(),
                    done: false,
                    ok: true,
                });
            }
        }
    }

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting on '{program}': {e}"))?;
    let err_lines = err_handle.join().unwrap_or_default();
    for line in &err_lines {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            on_event(SetupEvent {
                step: step.to_string(),
                message: trimmed.to_string(),
                done: false,
                ok: status.success(),
            });
        }
    }

    if !status.success() {
        let tail = err_lines
            .into_iter()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(if tail.is_empty() {
            format!("'{program}' exited with status {status}")
        } else {
            tail
        });
    }
    Ok(())
}

fn run_logged_command<F>(
    on_event: &F,
    step: &str,
    program: &str,
    args: &[&str],
    cwd: Option<&Path>,
) -> Result<(), String>
where
    F: Fn(SetupEvent),
{
    run_logged_command_with_env(on_event, step, program, args, cwd, &[])
}

fn probe_python_minor(prog: &str, prefix: &[&str]) -> Option<(u32, u32)> {
    let mut cmd = python_command(prog);
    cmd.args(prefix)
        .arg("-c")
        .arg("import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')");
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut parts = text.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some((major, minor))
}

fn find_system_python_cmd() -> Option<(String, Vec<&'static str>)> {
    let candidates: [(&str, Vec<&'static str>); 9] = [
        ("python3.12", vec![]),
        ("python3.11", vec![]),
        ("python3.13", vec![]),
        ("py", vec!["-3.12"]),
        ("py", vec!["-3.11"]),
        ("py", vec!["-3.13"]),
        ("python3", vec![]),
        ("python", vec![]),
        ("py", vec!["-3"]),
    ];
    let mut fallback: Option<(String, Vec<&'static str>)> = None;
    for (prog, prefix) in candidates {
        if let Some((major, minor)) = probe_python_minor(prog, &prefix) {
            if major == 3 && (11..=13).contains(&minor) {
                return Some((prog.to_string(), prefix));
            }
            if fallback.is_none() && major == 3 && minor >= 10 {
                fallback = Some((prog.to_string(), prefix));
            }
        }
    }
    fallback
}

fn uv_env_pairs() -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some(rt_dir) = user_runtime_dir() {
        let py_dir = rt_dir.join("python-versions");
        let cache_dir = rt_dir.join("uv-cache");
        let _ = std::fs::create_dir_all(&py_dir);
        let _ = std::fs::create_dir_all(&cache_dir);
        out.push((
            "UV_PYTHON_INSTALL_DIR".to_string(),
            py_dir.to_string_lossy().into_owned(),
        ));
        out.push((
            "UV_CACHE_DIR".to_string(),
            cache_dir.to_string_lossy().into_owned(),
        ));
    }
    out
}

fn create_python_venv<F>(
    on_event: &F,
    project_root: &Path,
    venv_dir: &Path,
    cwd: &Path,
) -> Result<(), String>
where
    F: Fn(SetupEvent),
{
    let venv_str = venv_dir.to_string_lossy().into_owned();

    // Prefer uv first: automatically fetches portable Python 3.12 with zero system Python needed.
    if let Some(uv_bin) = find_uv_executable(project_root) {
        on_event(SetupEvent {
            step: "venv".into(),
            message: format!(
                "Provisioning managed Python 3.12 runtime via uv at {}…",
                venv_dir.display()
            ),
            done: false,
            ok: true,
        });
        let owned_env = uv_env_pairs();
        let env_refs: Vec<(&str, &str)> = owned_env
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        if run_logged_command_with_env(
            on_event,
            "venv",
            &uv_bin,
            &["venv", "--python", "3.12", "--seed", &venv_str],
            Some(cwd),
            &env_refs,
        )
        .is_ok()
        {
            return Ok(());
        }
        on_event(SetupEvent {
            step: "venv".into(),
            message: "uv venv failed; falling back to system Python…".into(),
            done: false,
            ok: true,
        });
    }

    if let Some((sys_py, prefix)) = find_system_python_cmd() {
        on_event(SetupEvent {
            step: "venv".into(),
            message: format!("Creating Python virtual environment at {}…", venv_dir.display()),
            done: false,
            ok: true,
        });
        let mut args: Vec<&str> = prefix;
        args.push("-m");
        args.push("venv");
        args.push(&venv_str);
        return run_logged_command(on_event, "venv", &sys_py, &args, Some(cwd));
    }

    Err(
        "Python 3.11-3.13 was not found and uv is unavailable. Install Python 3.12 or uv first."
            .to_string(),
    )
}

fn ensure_ffmpeg_installed<F>(
    on_event: &F,
    project_root: &Path,
    python_bin: &str,
) -> Result<(), String>
where
    F: Fn(SetupEvent),
{
    let rt_dir = user_runtime_dir()
        .ok_or_else(|| "Unable to resolve local application data directory for FFmpeg.".to_string())?;
    let ff_bin = rt_dir.join("ffmpeg").join("bin");
    let ff_bin_str = ff_bin.to_string_lossy().into_owned();
    let root_str = project_root.to_string_lossy().into_owned();

    on_event(SetupEvent {
        step: "ffmpeg".into(),
        message: format!("Installing static FFmpeg + FFprobe into {}…", ff_bin.display()),
        done: false,
        ok: true,
    });

    run_logged_command_with_env(
        on_event,
        "ffmpeg",
        python_bin,
        &["-u", "-m", "pipeline.bootstrap_ffmpeg", "--dest", &ff_bin_str],
        Some(project_root),
        &[("PYTHONPATH", &root_str)],
    )
}

fn run_pip_install<F>(
    on_event: &F,
    step: &str,
    uv_bin: Option<&str>,
    python_bin: &str,
    pip_args: &[&str],
    project_root: &Path,
) -> Result<(), String>
where
    F: Fn(SetupEvent),
{
    if let Some(uv) = uv_bin {
        let owned_env = uv_env_pairs();
        let env_refs: Vec<(&str, &str)> = owned_env
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let mut args = vec!["pip", "install", "--python", python_bin];
        args.extend_from_slice(pip_args);
        if run_logged_command_with_env(on_event, step, uv, &args, Some(project_root), &env_refs)
            .is_ok()
        {
            return Ok(());
        }
        on_event(SetupEvent {
            step: step.to_string(),
            message: "uv pip install failed; retrying with standard pip…".into(),
            done: false,
            ok: true,
        });
    }

    let mut args = vec!["-m", "pip", "install"];
    args.extend_from_slice(pip_args);
    run_logged_command(on_event, step, python_bin, &args, Some(project_root))
}

pub fn install_python_dependencies<F>(on_event: F) -> Result<EnvStatus, String>
where
    F: Fn(SetupEvent),
{
    let project_root = find_project_root()?;
    let req_file = project_root.join("requirements.txt");
    if !req_file.is_file() {
        return Err("Could not locate requirements.txt to install packages.".to_string());
    }

    let current_env = inspect_environment();
    let uv_bin = find_uv_executable(&project_root);

    // Keep an existing repo-local .venv if present (developer checkout), otherwise ALWAYS store
    // the managed venv in persistent user app data so future app updates reuse it with zero setup.
    let (target_venv_dir, target_venv_py) = if current_env.runtime_mode == "bundled"
        && Path::new(&current_env.python_path).is_file()
    {
        (None, PathBuf::from(&current_env.python_path))
    } else if project_root.join(".venv").is_dir() {
        let venv_dir = project_root.join(".venv");
        let py = venv_python_path(&venv_dir);
        if !py.is_file() {
            create_python_venv(&on_event, &project_root, &venv_dir, &project_root)?;
        }
        (Some(venv_dir), py)
    } else if let Some(rt_dir) = user_runtime_dir() {
        let _ = std::fs::create_dir_all(&rt_dir);
        let venv_dir = rt_dir.join(".venv");
        let py = venv_python_path(&venv_dir);
        if !py.is_file() {
            create_python_venv(&on_event, &project_root, &venv_dir, &rt_dir)?;
        }
        (Some(venv_dir), py)
    } else {
        let venv_dir = project_root.join(".venv");
        let py = venv_python_path(&venv_dir);
        if !py.is_file() {
            create_python_venv(&on_event, &project_root, &venv_dir, &project_root)?;
        }
        (Some(venv_dir), py)
    };

    let py_str = target_venv_py.to_string_lossy().into_owned();
    let needs_py_install = !current_env.python_ok
        || !current_env.missing_packages.is_empty()
        || requirements_sync_needed(&project_root, &py_str, &current_env.runtime_mode);

    if needs_py_install {
        if uv_bin.is_none() {
            on_event(SetupEvent {
                step: "pip".into(),
                message: "Upgrading pip…".into(),
                done: false,
                ok: true,
            });
            run_logged_command(
                &on_event,
                "pip",
                &py_str,
                &["-m", "pip", "install", "--upgrade", "pip"],
                Some(&project_root),
            )?;
        }

        #[cfg(not(target_os = "macos"))]
        if !current_env.python_found || current_env.missing_packages.iter().any(|p| p == "torch") {
            on_event(SetupEvent {
                step: "torch".into(),
                message: "Installing PyTorch CPU wheel (this may take a few minutes)…".into(),
                done: false,
                ok: true,
            });
            let _ = run_pip_install(
                &on_event,
                "torch",
                uv_bin.as_deref(),
                &py_str,
                &[
                    "--index-url",
                    "https://download.pytorch.org/whl/cpu",
                    "torch<2.16",
                    "torchvision",
                ],
                &project_root,
            );
        }

        let req_str = req_file.to_string_lossy().into_owned();
        on_event(SetupEvent {
            step: "requirements".into(),
            message: format!("Installing Python packages from {}…", req_file.display()),
            done: false,
            ok: true,
        });
        run_pip_install(
            &on_event,
            "requirements",
            uv_bin.as_deref(),
            &py_str,
            &["-r", &req_str],
            &project_root,
        )?;

        if let (Some(venv_dir), Some(fp)) = (&target_venv_dir, requirements_fingerprint(&req_file)) {
            let _ = std::fs::write(venv_dir.join(REQ_STAMP_FILE), fp);
        }
    }

    // Automatically install static FFmpeg + FFprobe into persistent runtime if missing on PATH.
    if !current_env.ffmpeg_ok || !current_env.ffprobe_ok {
        ensure_ffmpeg_installed(&on_event, &project_root, &py_str)?;
    }

    let updated = inspect_environment();
    on_event(SetupEvent {
        step: "complete".into(),
        message: if updated.python_ok && updated.ffmpeg_ok && updated.ffprobe_ok {
            "Runtime setup complete — ready to dub!".into()
        } else {
            "Runtime dependency check finished.".into()
        },
        done: true,
        ok: updated.python_ok && updated.ffmpeg_ok,
    });
    Ok(updated)
}

pub fn install_cuda_runtime<F>(on_event: F) -> Result<EnvStatus, String>
where
    F: Fn(SetupEvent),
{
    let project_root = find_project_root()?;
    let current_env = inspect_environment();
    if !current_env.python_found {
        return Err(
            "Python runtime not found yet. Run 'Install / Repair Runtime' first.".to_string(),
        );
    }
    let uv_bin = find_uv_executable(&project_root);
    on_event(SetupEvent {
        step: "cuda".into(),
        message: "Installing PyTorch CUDA 12.4 wheel and onnxruntime-gpu…".into(),
        done: false,
        ok: true,
    });
    run_pip_install(
        &on_event,
        "cuda",
        uv_bin.as_deref(),
        &current_env.python_path,
        &[
            "--upgrade",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
            "torch<2.16",
            "torchvision",
        ],
        &project_root,
    )?;
    let _ = run_pip_install(
        &on_event,
        "cuda",
        uv_bin.as_deref(),
        &current_env.python_path,
        &["--upgrade", "onnxruntime-gpu"],
        &project_root,
    );
    let updated = inspect_environment();
    on_event(SetupEvent {
        step: "complete".into(),
        message: if updated.cuda_ok {
            "CUDA acceleration is active.".into()
        } else {
            "CUDA packages installed; verify NVIDIA drivers are up to date.".into()
        },
        done: true,
        ok: updated.cuda_ok,
    });
    Ok(updated)
}
