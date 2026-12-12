//! Kimodo Studio: yerel web sunucusu.
//! - Python Kimodo worker'ını alt süreç olarak çalıştırır, izler, çökerse yeniden başlatır.
//! - İş kuyruğu tutar; worker'a her seferinde tek iş gönderir.
//! - Kütüphane (üretilen animasyonlar) listeleme/yeniden adlandırma/kaydetme/silme.
//! - SSE ile canlı durum, ilerleme ve log akışı.

use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use futures::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    convert::Infallible,
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{ChildStdin, Command},
    sync::{broadcast, Mutex, Notify},
};
use tokio_stream::{wrappers::BroadcastStream, StreamExt};
use tower_http::services::ServeDir;

// ---------- yapılandırma ----------

#[derive(Clone)]
struct Config {
    python: PathBuf,
    worker_script: PathBuf,
    kimodo_repo: PathBuf,
    library: PathBuf,
    legacy_output: PathBuf,
    web: PathBuf,
    port: u16,
    blender: PathBuf,
    blender_script: PathBuf,
    skin_npz: PathBuf,
    /// GPU budget (GiB) for the 8B text encoder; the worker clamps it to free VRAM - 1 GiB.
    encoder_gpu_gib: String,
    timeouts: Timeouts,
}

/// Watchdog limits in seconds (env-configurable). A job is killed when the worker
/// prints nothing at all for `silence`, makes no progress (stage change, denoising
/// step, tqdm update) for `stall`, or runs longer than `job` in total.
#[derive(Clone, Copy, Serialize)]
struct Timeouts {
    startup: u64,
    silence: u64,
    stall: u64,
    job: u64,
    cancel_grace: u64,
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

impl Config {
    fn from_env() -> Self {
        let studio = std::env::var("KIMODO_STUDIO_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."));
        let workspace = std::env::var("KIMODO_WORKSPACE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(std::env::var("USERPROFILE").unwrap_or_default())
                    .join("kimodo-rx6650")
            });
        Config {
            python: std::env::var("KIMODO_PYTHON")
                .map(PathBuf::from)
                .unwrap_or_else(|_| workspace.join(".venv").join("Scripts").join("python.exe")),
            worker_script: std::env::var("KIMODO_WORKER_SCRIPT")
                .map(PathBuf::from)
                .unwrap_or_else(|_| studio.join("worker").join("kimodo_worker.py")),
            encoder_gpu_gib: std::env::var("KIMODO_ENCODER_GPU_GIB")
                .ok()
                .filter(|v| v.parse::<f64>().is_ok())
                .unwrap_or_else(|| "4".into()),
            timeouts: Timeouts {
                // cold start (Kimodo load) is ~190 s
                startup: env_u64("KIMODO_STARTUP_TIMEOUT_SEC", 600),
                // the worker sends a heartbeat every 5 s while a job runs
                silence: env_u64("KIMODO_SILENCE_TIMEOUT_SEC", 120),
                // the longest legit step without progress is loading the 8B encoder
                stall: env_u64("KIMODO_STALL_TIMEOUT_SEC", 600),
                job: env_u64("KIMODO_JOB_TIMEOUT_SEC", 1800),
                cancel_grace: env_u64("KIMODO_CANCEL_GRACE_SEC", 15),
            },
            kimodo_repo: workspace.join("kimodo"),
            legacy_output: workspace.join("kimodo").join("output"),
            library: std::env::var("KIMODO_LIBRARY")
                .map(PathBuf::from)
                .unwrap_or_else(|_| studio.join("library")),
            web: studio.join("web"),
            blender: std::env::var("BLENDER")
                .map(PathBuf::from)
                .unwrap_or_else(|_| {
                    PathBuf::from(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
                }),
            blender_script: studio.join("blender").join("kimodo_to_fbx.py"),
            skin_npz: workspace
                .join(r"kimodo\kimodo\assets\skeletons\somaskel77\skin_standard.npz"),
            port: std::env::var("PORT")
                .ok()
                .and_then(|p| p.parse().ok())
                .unwrap_or(8787),
        }
    }
}

// ---------- durum ----------

#[derive(Clone, Serialize, Deserialize)]
struct Job {
    id: String,
    name: String,
    prompt: String,
    duration: f64,
    steps: u32,
    seed: Option<u64>,
    #[serde(default)]
    postprocess: bool,
    #[serde(default = "yes")]
    ground_fix: bool,
    #[serde(default)]
    segments: Option<Value>,
    #[serde(default)]
    constraints: Option<Value>,
    status: String, // queued | running | cancelling | done | failed | cancelled
    message: Option<String>,
    created: u64,
    started: Option<u64>,
    gen_sec: Option<f64>,
    checks: Option<Value>,
    /// Current worker stage while running (text_encoding, encoder_loading, generating, denoising, exporting).
    #[serde(default)]
    stage: Option<String>,
    /// Last time (epoch s) the worker reported progress for this job.
    #[serde(default)]
    last_activity: Option<u64>,
    #[serde(default)]
    finished: Option<u64>,
}

struct Worker {
    status: String, // starting | ready | busy | dead
    info: Value,
    stdin: Option<ChildStdin>,
    busy: Option<String>,
    restarts: u32,
    last_rss: Option<f64>,
    pid: Option<u32>,
    /// When `status` last changed (epoch s).
    state_since: u64,
    /// Any worker output (log line, heartbeat, event).
    last_output: u64,
    /// Real progress: stage change, denoising step, tqdm update.
    last_progress: u64,
    job_started: Option<u64>,
    stage: Option<String>,
    stage_detail: Value,
    /// (job id, when cancel was requested) for a running job.
    cancelling: Option<(String, u64)>,
}

impl Worker {
    fn set_status(&mut self, s: &str) {
        if self.status != s {
            self.status = s.into();
            self.state_since = now();
        }
    }
}

struct App {
    cfg: Config,
    jobs: Mutex<Vec<Job>>,
    worker: Mutex<Worker>,
    logs: Mutex<VecDeque<String>>,
    events: broadcast::Sender<String>,
    restart: Notify,
    counter: std::sync::atomic::AtomicU64,
}

type Shared = Arc<App>;

fn yes() -> bool {
    true
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

impl App {
    fn emit(&self, v: Value) {
        let _ = self.events.send(v.to_string());
    }
    async fn log(&self, line: String) {
        let mut l = self.logs.lock().await;
        if l.len() >= 400 {
            l.pop_front();
        }
        l.push_back(line.clone());
        drop(l);
        self.emit(json!({"type": "log", "line": line}));
    }
    async fn worker_snapshot(&self) -> Value {
        let w = self.worker.lock().await;
        json!({
            "status": w.status, "info": w.info, "busy": w.busy, "restarts": w.restarts, "rss_gib": w.last_rss,
            "pid": w.pid, "state_since": w.state_since, "last_output": w.last_output,
            "last_progress": w.last_progress, "job_started": w.job_started,
            "stage": w.stage, "stage_detail": w.stage_detail,
            "cancelling": w.cancelling.as_ref().map(|c| &c.0),
            "encoder_gpu_gib": self.cfg.encoder_gpu_gib, "timeouts": self.cfg.timeouts,
            "server_time": now(),
        })
    }
    async fn emit_worker(&self) {
        let s = self.worker_snapshot().await;
        self.emit(json!({"type": "worker", "worker": s}));
    }
    async fn update_job<F: FnOnce(&mut Job)>(&self, id: &str, f: F) {
        let mut jobs = self.jobs.lock().await;
        if let Some(j) = jobs.iter_mut().find(|j| j.id == id) {
            f(j);
            let j = j.clone();
            drop(jobs);
            self.emit(json!({"type": "job", "job": j}));
        }
    }
}

async fn send_line(w: &mut Worker, v: &Value) -> bool {
    if let Some(stdin) = w.stdin.as_mut() {
        let line = format!("{}\n", v);
        stdin.write_all(line.as_bytes()).await.is_ok() && stdin.flush().await.is_ok()
    } else {
        false
    }
}

/// Worker boştaysa sıradaki işi gönder.
async fn dispatch(app: &Shared) {
    let mut w = app.worker.lock().await;
    if w.status != "ready" || w.busy.is_some() {
        return;
    }
    let mut jobs = app.jobs.lock().await;
    let Some(job) = jobs.iter_mut().find(|j| j.status == "queued") else {
        return;
    };
    let msg = json!({
        "id": job.id, "prompt": job.prompt, "duration": job.duration, "steps": job.steps,
        "seed": job.seed, "name": job.name, "out_dir": app.cfg.library, "postprocess": job.postprocess, "ground_fix": job.ground_fix,
        "segments": job.segments, "constraints": job.constraints,
    });
    if send_line(&mut w, &msg).await {
        let t = now();
        job.status = "running".into();
        job.started = Some(t);
        job.stage = Some("dispatched".into());
        job.last_activity = Some(t);
        w.busy = Some(job.id.clone());
        w.set_status("busy");
        w.job_started = Some(t);
        w.last_progress = t;
        w.last_output = t;
        w.stage = Some("dispatched".into());
        w.stage_detail = json!({});
        let j = job.clone();
        drop(jobs);
        drop(w);
        app.emit(json!({"type": "job", "job": j}));
        app.emit_worker().await;
    }
}

async fn handle_proto(app: &Shared, v: Value) {
    let ev = v["event"].as_str().unwrap_or("");
    match ev {
        "ready" => {
            {
                let mut w = app.worker.lock().await;
                w.set_status("ready");
                w.last_rss = v["rss_gib"].as_f64();
                w.info = v.clone();
                let msg = json!({"cmd": "export_skin", "out_dir": app.cfg.library});
                send_line(&mut w, &msg).await;
            }
            app.log(format!("[studio] worker hazır: {}", v)).await;
            app.emit_worker().await;
            dispatch(app).await;
        }
        "done" | "error" => {
            let id = v["id"].as_str().unwrap_or("").to_string();
            if id.is_empty() {
                // A control command (export_skin/convert) failed: not a job, keep `busy` as it is.
                app.log(format!("[worker hata] {}", v["message"])).await;
                if let Some(t) = v["trace"].as_str() {
                    app.log(format!("[worker hata] {}", t)).await;
                }
                return;
            }
            let ok = ev == "done" && v["ok"].as_bool().unwrap_or(false);
            let cancelled = v["cancelled"].as_bool().unwrap_or(false);
            let msg = if ev == "error" {
                v["message"].as_str().map(String::from)
            } else if !ok {
                Some("Doğrulama başarısız (checks)".into())
            } else {
                None
            };
            if ev == "error" {
                if let Some(t) = v["trace"].as_str() {
                    app.log(format!("[worker hata] {}", t)).await;
                }
            }
            app.update_job(&id, |j| {
                j.status = if ok {
                    "done"
                } else if cancelled {
                    "cancelled"
                } else {
                    "failed"
                }
                .into();
                j.message = msg;
                j.gen_sec = v["gen_sec"].as_f64();
                j.checks = v.get("checks").cloned();
                j.stage = None;
                j.finished = Some(now());
            })
            .await;
            {
                let mut w = app.worker.lock().await;
                if w.busy.as_deref() == Some(id.as_str()) {
                    w.busy = None;
                    w.job_started = None;
                    w.stage = None;
                    w.stage_detail = json!({});
                    w.cancelling = None;
                    if w.status == "busy" {
                        w.set_status("ready");
                    }
                }
                if let Some(r) = v["rss_gib"].as_f64() {
                    w.last_rss = Some(r);
                }
            }
            app.emit_worker().await;
            if ev == "done" {
                app.emit(json!({"type": "library"}));
            }
            dispatch(app).await;
        }
        "converted" | "skin_ready" => {
            app.emit(json!({"type": "library"}));
        }
        "progress" | "heartbeat" => {
            let id = v["id"].as_str().unwrap_or("").to_string();
            let stage = v["stage"].as_str().map(String::from);
            let t = now();
            {
                let mut w = app.worker.lock().await;
                if ev == "progress" {
                    // a heartbeat only proves the process is alive, not that the job advances
                    w.last_progress = t;
                    if stage.is_some() {
                        w.stage = stage.clone();
                    }
                    w.stage_detail = v.clone();
                }
                if let Some(r) = v["rss_gib"].as_f64() {
                    w.last_rss = Some(r);
                }
            }
            if ev == "progress" && !id.is_empty() {
                app.update_job(&id, |j| {
                    if stage.is_some() {
                        j.stage = stage.clone();
                    }
                    j.last_activity = Some(t);
                })
                .await;
            }
            app.emit(json!({"type": ev, "data": v}));
        }
        "cancel_ack" => app.log(format!("[studio] iptal alındı: {}", v)).await,
        "pong" => app.emit(json!({"type": "pong", "data": v})),
        "fatal" => app.log(format!("[worker FATAL] {}", v["message"])).await,
        _ => {}
    }
}

/// Kills the worker and its children (the venv python.exe is a launcher with a child interpreter).
async fn kill_tree(child: &mut tokio::process::Child) {
    if let Some(pid) = child.id() {
        #[cfg(windows)]
        {
            let _ = Command::new("taskkill")
                .args(["/T", "/F", "/PID", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
        let _ = pid;
    }
    let _ = child.kill().await;
}

/// Returns a reason when the worker must be killed: stuck startup, silent or stalled job,
/// job over its time budget, or a cancel the worker did not honour in time.
async fn watchdog(app: &Shared) -> String {
    let to = app.cfg.timeouts;
    let mut tick = tokio::time::interval(Duration::from_secs(2));
    loop {
        tick.tick().await;
        let w = app.worker.lock().await;
        let t = now();
        if w.status == "starting" && t.saturating_sub(w.state_since) > to.startup {
            return format!("worker {} sn içinde hazır olmadı", to.startup);
        }
        if let Some((_, since)) = &w.cancelling {
            if t.saturating_sub(*since) > to.cancel_grace {
                return "iptal: worker durduruldu".into();
            }
        }
        if w.busy.is_some() {
            let stage = w.stage.clone().unwrap_or_default();
            if t.saturating_sub(w.last_output) > to.silence {
                return format!("zaman aşımı: worker {} sn hiç çıktı vermedi (aşama: {stage})", to.silence);
            }
            if t.saturating_sub(w.last_progress) > to.stall {
                return format!("zaman aşımı: {} sn ilerleme yok (aşama: {stage})", to.stall);
            }
            if let Some(s) = w.job_started {
                if t.saturating_sub(s) > to.job {
                    return format!("zaman aşımı: iş {} sn sınırını aştı (aşama: {stage})", to.job);
                }
            }
        }
    }
}

/// Worker'ı başlatır, izler, çökerse yeniden başlatır.
async fn supervisor(app: Shared) {
    let mut backoff = 3u64;
    loop {
        {
            let mut w = app.worker.lock().await;
            w.set_status("starting");
            w.busy = None;
            w.stdin = None;
            w.job_started = None;
            w.stage = None;
            w.stage_detail = json!({});
            w.cancelling = None;
            w.last_output = now();
        }
        app.emit_worker().await;
        app.log(format!(
            "[studio] worker başlatılıyor: {}",
            app.cfg.worker_script.display()
        ))
        .await;

        let child = Command::new(&app.cfg.python)
            .arg("-u")
            .arg(&app.cfg.worker_script)
            .current_dir(&app.cfg.kimodo_repo)
            // The encoder runs on the GPU split (clamped to free VRAM by the worker), not on the CPU.
            .env("KIMODO_ENCODER_GPU_GIB", &app.cfg.encoder_gpu_gib)
            .env("TEXT_ENCODER_MODE", "local")
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn();
        let mut child = match child {
            Ok(c) => c,
            Err(e) => {
                app.log(format!("[studio] worker başlatılamadı: {e}")).await;
                app.worker.lock().await.set_status("dead");
                app.emit_worker().await;
                tokio::time::sleep(Duration::from_secs(30)).await;
                continue;
            }
        };
        {
            let mut w = app.worker.lock().await;
            w.stdin = child.stdin.take();
            w.pid = child.id();
        }

        let out = child.stdout.take().unwrap();
        let err = child.stderr.take().unwrap();
        let a1 = app.clone();
        let t_out = tokio::spawn(async move {
            let mut lines = BufReader::new(out).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                a1.worker.lock().await.last_output = now();
                if let Some(rest) = line.strip_prefix("@@") {
                    if let Ok(v) = serde_json::from_str::<Value>(rest) {
                        handle_proto(&a1, v).await;
                        continue;
                    }
                }
                a1.log(line).await;
            }
        });
        let a2 = app.clone();
        let t_err = tokio::spawn(async move {
            // tqdm redraws with \r and only writes \n at the end, so read raw chunks and
            // split on both \r and \n; otherwise live progress arrives only when a bar is done.
            let mut reader = err;
            let mut chunk = [0u8; 4096];
            let mut pending: Vec<u8> = Vec::new();
            loop {
                let n = match reader.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                pending.extend_from_slice(&chunk[..n]);
                let mut parts = Vec::new();
                while let Some(pos) = pending.iter().position(|&b| b == b'\r' || b == b'\n') {
                    let part: Vec<u8> = pending.drain(..=pos).collect();
                    parts.push(String::from_utf8_lossy(&part[..part.len() - 1]).trim().to_string());
                }
                if pending.len() > 16384 {
                    parts.push(String::from_utf8_lossy(&pending).trim().to_string());
                    pending.clear();
                }
                for part in parts.into_iter().filter(|p| !p.is_empty()) {
                    let t = now();
                    let is_tqdm = part.contains("it/s]") || part.contains("s/it]") || part.contains("it/s ]");
                    {
                        let mut w = a2.worker.lock().await;
                        w.last_output = t;
                        if is_tqdm {
                            w.last_progress = t;
                            w.stage_detail["tqdm"] = json!(part);
                        }
                    }
                    if is_tqdm {
                        a2.emit(json!({"type": "tqdm", "line": part}));
                    } else {
                        a2.log(part).await;
                    }
                }
            }
        });

        let started = std::time::Instant::now();
        // Some(reason) when the worker was killed on purpose (restart request or watchdog).
        let killed: Option<String> = tokio::select! {
            r = child.wait() => { app.log(format!("[studio] worker çıktı: {:?}", r)).await; None }
            _ = app.restart.notified() => {
                kill_tree(&mut child).await;
                app.log("[studio] worker yeniden başlatılıyor (istek)".into()).await;
                Some("Worker yeniden başlatıldı".into())
            }
            reason = watchdog(&app) => {
                app.log(format!("[studio] watchdog: {reason}; worker yeniden başlatılıyor")).await;
                kill_tree(&mut child).await;
                Some(reason)
            }
        };
        let manual = killed.is_some();
        let _ = child.wait().await;
        // stdout closes once every process holding the pipe is gone; don't hang if one survives
        if tokio::time::timeout(Duration::from_secs(10), t_out).await.is_err() {
            app.log("[studio] worker stdout 10 sn içinde kapanmadı".into()).await;
        }
        t_err.abort();

        let (busy, cancelling) = {
            let mut w = app.worker.lock().await;
            w.set_status("dead");
            w.stdin = None;
            w.pid = None;
            w.restarts += 1;
            w.job_started = None;
            w.stage = None;
            (w.busy.take(), w.cancelling.take())
        };
        if let Some(id) = busy {
            // Çökme sırasında çalışan işi tekrar kuyruğa koyma: aynı iş tekrar çökertebilir.
            // Queued jobs stay queued and run on the new worker.
            let was_cancelled = cancelling.as_ref().map(|c| c.0.as_str()) == Some(id.as_str());
            let reason = killed.clone();
            app.update_job(&id, |j| {
                j.status = if was_cancelled { "cancelled" } else { "failed" }.into();
                j.message = Some(reason.unwrap_or_else(|| "Worker çöktü (OOM?)".into()));
                j.stage = None;
                j.finished = Some(now());
            })
            .await;
        }
        app.emit_worker().await;
        if started.elapsed() > Duration::from_secs(600) || manual {
            backoff = 3;
        } else {
            backoff = (backoff * 2).min(120);
        }
        tokio::time::sleep(Duration::from_secs(if manual { 1 } else { backoff })).await;
    }
}

// ---------- yardımcılar ----------

fn valid_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() <= 64
        && !n.starts_with('_')
        && n.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn slug(prompt: &str) -> String {
    let mut s = String::new();
    for c in prompt.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c);
        } else if !s.ends_with('-') {
            s.push('-');
        }
        if s.len() >= 32 {
            break;
        }
    }
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        "motion".into()
    } else {
        s
    }
}

const EXTS: [&str; 6] = [".json", ".npz", ".bvh", ".view.bin", ".fbx", ".glb"];

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({"error": msg}))).into_response()
}

// ---------- HTTP ----------

#[derive(Deserialize)]
struct NewJob {
    #[serde(default)]
    prompt: String,
    duration: Option<f64>,
    steps: Option<u32>,
    seed: Option<u64>,
    name: Option<String>,
    count: Option<u32>,
    postprocess: Option<bool>,
    ground_fix: Option<bool>,
    segments: Option<Vec<Segment>>,
    constraints: Option<Vec<Value>>,
}

#[derive(Deserialize, Serialize, Clone)]
struct Segment {
    prompt: String,
    duration: f64,
}

async fn create_job(State(app): State<Shared>, Json(req): Json<NewJob>) -> Response {
    let segs = req.segments.clone().filter(|v| !v.is_empty());
    if let Some(sg) = &segs {
        if sg.len() > 8 {
            return err(StatusCode::BAD_REQUEST, "en fazla 8 segment");
        }
        for x in sg {
            if x.prompt.trim().is_empty()
                || x.prompt.len() > 500
                || !(0.5..=10.0).contains(&x.duration)
            {
                return err(
                    StatusCode::BAD_REQUEST,
                    "her segmentte prompt dolu ve süre 0.5-10 sn olmalı",
                );
            }
        }
        if sg.iter().map(|x| x.duration).sum::<f64>() > 20.0 {
            return err(StatusCode::BAD_REQUEST, "toplam süre en fazla 20 sn");
        }
    }
    let prompt = match &segs {
        Some(sg) => sg
            .iter()
            .map(|x| x.prompt.trim())
            .collect::<Vec<_>>()
            .join(" | "),
        None => req.prompt.trim().to_string(),
    };
    if prompt.is_empty() || prompt.len() > 4000 {
        return err(StatusCode::BAD_REQUEST, "prompt boş ya da çok uzun");
    }
    let duration = match &segs {
        Some(sg) => sg.iter().map(|x| x.duration).sum(),
        None => req.duration.unwrap_or(3.0),
    };
    if segs.is_none() && !(0.5..=10.0).contains(&duration) {
        return err(StatusCode::BAD_REQUEST, "süre 0.5-10 sn olmalı");
    }
    if req.constraints.as_ref().map_or(0, |c| c.len()) > 32 {
        return err(StatusCode::BAD_REQUEST, "en fazla 32 kısıt");
    }
    let steps = req.steps.unwrap_or(50).clamp(5, 200);
    if let Some(n) = &req.name {
        if !n.is_empty() && !valid_name(n) {
            return err(
                StatusCode::BAD_REQUEST,
                "isim yalnızca harf, rakam, - ve _ içerebilir",
            );
        }
    }
    let count = req.count.unwrap_or(1).clamp(1, 8);
    let mut created = vec![];
    for i in 0..count {
        let n = app
            .counter
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let id = format!("{}{:03}", now(), n % 1000);
        let base = req
            .name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| slug(&prompt));
        let segments = segs.as_ref().map(|sg| serde_json::to_value(sg).unwrap());
        let mut name = if count > 1 {
            format!("{base}-{i:02}")
        } else {
            base.clone()
        };
        let mut k = 1;
        while app.cfg.library.join(format!("{name}.json")).exists()
            || app
                .jobs
                .lock()
                .await
                .iter()
                .any(|j| j.name == name && j.status != "failed")
        {
            k += 1;
            name = format!(
                "{}-{k}",
                if count > 1 {
                    format!("{base}-{i:02}")
                } else {
                    base.clone()
                }
            );
        }
        let job = Job {
            id,
            name,
            prompt: prompt.clone(),
            duration,
            steps,
            seed: req.seed.map(|s| s + i as u64),
            postprocess: req.postprocess.unwrap_or(true),
            ground_fix: req.ground_fix.unwrap_or(true),
            segments,
            constraints: req.constraints.clone().map(Value::from),
            status: "queued".into(),
            message: None,
            created: now(),
            started: None,
            gen_sec: None,
            checks: None,
            stage: None,
            last_activity: None,
            finished: None,
        };
        {
            let mut jobs = app.jobs.lock().await;
            jobs.push(job.clone());
            let excess = jobs.len().saturating_sub(300);
            jobs.drain(0..excess);
        }
        app.emit(json!({"type": "job", "job": job}));
        created.push(job);
    }
    dispatch(&app).await;
    Json(json!({"jobs": created})).into_response()
}

/// Cancels a queued job at once. A running job gets a cooperative cancel (checked before
/// every denoising step and after text encoding); if the worker does not stop it within
/// `cancel_grace` seconds the watchdog kills and restarts the worker. Queued jobs survive.
async fn cancel_job(State(app): State<Shared>, Path(id): Path<String>) -> Response {
    let mut state = String::new();
    app.update_job(&id, |j| {
        state = j.status.clone();
        if j.status == "queued" {
            j.status = "cancelled".into();
            j.finished = Some(now());
        }
    })
    .await;
    match state.as_str() {
        "queued" => Json(json!({"ok": true, "status": "cancelled"})).into_response(),
        "running" | "cancelling" => {
            let sent = {
                let mut w = app.worker.lock().await;
                if w.busy.as_deref() != Some(id.as_str()) {
                    false
                } else {
                    if w.cancelling.is_none() {
                        w.cancelling = Some((id.clone(), now()));
                    }
                    send_line(&mut w, &json!({"cmd": "cancel", "id": id})).await
                }
            };
            if !sent {
                return err(StatusCode::CONFLICT, "iş worker'da çalışmıyor");
            }
            app.update_job(&id, |j| j.status = "cancelling".into()).await;
            app.emit_worker().await;
            Json(json!({"ok": true, "status": "cancelling"})).into_response()
        }
        "" => err(StatusCode::NOT_FOUND, "iş bulunamadı"),
        _ => err(StatusCode::CONFLICT, "iş zaten bitti"),
    }
}

async fn status(State(app): State<Shared>) -> Json<Value> {
    let jobs = app.jobs.lock().await.clone();
    let logs: Vec<String> = app
        .logs
        .lock()
        .await
        .iter()
        .rev()
        .take(150)
        .rev()
        .cloned()
        .collect();
    Json(json!({"worker": app.worker_snapshot().await, "jobs": jobs, "logs": logs}))
}

async fn restart_worker(State(app): State<Shared>) -> Json<Value> {
    app.restart.notify_one();
    Json(json!({"ok": true}))
}

async fn library(State(app): State<Shared>) -> Json<Value> {
    let mut items = vec![];
    if let Ok(mut rd) = tokio::fs::read_dir(&app.cfg.library).await {
        while let Ok(Some(e)) = rd.next_entry().await {
            let fname = e.file_name().to_string_lossy().to_string();
            let Some(stem) = fname.strip_suffix(".json") else {
                continue;
            };
            if stem.starts_with('_') {
                continue;
            }
            if let Ok(txt) = tokio::fs::read_to_string(e.path()).await {
                if let Ok(mut v) = serde_json::from_str::<Value>(&txt) {
                    v["name"] = json!(stem);
                    v["has_view"] =
                        json!(app.cfg.library.join(format!("{stem}.view.bin")).exists());
                    v["has_bvh"] = json!(app.cfg.library.join(format!("{stem}.bvh")).exists());
                    v["has_fbx"] = json!(app.cfg.library.join(format!("{stem}.fbx")).exists());
                    items.push(v);
                }
            }
        }
    }
    items.sort_by(|a, b| {
        b["created"]
            .as_str()
            .unwrap_or("")
            .cmp(a["created"].as_str().unwrap_or(""))
    });
    Json(json!({"items": items}))
}

#[derive(Deserialize)]
struct Patch {
    saved: Option<bool>,
    rename: Option<String>,
    note: Option<String>,
}

async fn patch_item(
    State(app): State<Shared>,
    Path(name): Path<String>,
    Json(p): Json<Patch>,
) -> Response {
    if !valid_name(&name) {
        return err(StatusCode::BAD_REQUEST, "geçersiz isim");
    }
    let lib = &app.cfg.library;
    let meta_path = lib.join(format!("{name}.json"));
    let Ok(txt) = tokio::fs::read_to_string(&meta_path).await else {
        return err(StatusCode::NOT_FOUND, "bulunamadı");
    };
    let mut meta: Value = serde_json::from_str(&txt).unwrap_or(json!({}));
    if let Some(s) = p.saved {
        meta["saved"] = json!(s);
    }
    if let Some(n) = p.note {
        meta["note"] = json!(n);
    }
    let mut final_name = name.clone();
    if let Some(new) = p.rename.filter(|n| n != &name) {
        if !valid_name(&new) {
            return err(
                StatusCode::BAD_REQUEST,
                "isim yalnızca harf, rakam, - ve _ içerebilir",
            );
        }
        if lib.join(format!("{new}.json")).exists() {
            return err(StatusCode::CONFLICT, "bu isimde bir kayıt var");
        }
        for ext in EXTS {
            let from = lib.join(format!("{name}{ext}"));
            if from.exists() {
                if let Err(e) = tokio::fs::rename(&from, lib.join(format!("{new}{ext}"))).await {
                    return err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
                }
            }
        }
        final_name = new;
    }
    let path = lib.join(format!("{final_name}.json"));
    if let Err(e) = tokio::fs::write(&path, serde_json::to_string_pretty(&meta).unwrap()).await {
        return err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
    }
    app.emit(json!({"type": "library"}));
    Json(json!({"ok": true, "name": final_name})).into_response()
}

async fn delete_item(State(app): State<Shared>, Path(name): Path<String>) -> Response {
    if !valid_name(&name) {
        return err(StatusCode::BAD_REQUEST, "geçersiz isim");
    }
    for ext in EXTS {
        let _ = tokio::fs::remove_file(app.cfg.library.join(format!("{name}{ext}"))).await;
    }
    app.emit(json!({"type": "library"}));
    Json(json!({"ok": true})).into_response()
}

/// kimodo/output altındaki eski NPZ/BVH'leri kütüphaneye kopyalar.
async fn import_legacy(State(app): State<Shared>) -> Response {
    let mut imported = vec![];
    let Ok(mut rd) = tokio::fs::read_dir(&app.cfg.legacy_output).await else {
        return err(StatusCode::NOT_FOUND, "eski çıktı klasörü yok");
    };
    let mut w = app.worker.lock().await;
    if w.stdin.is_none() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "worker hazır değil");
    }
    while let Ok(Some(e)) = rd.next_entry().await {
        let fname = e.file_name().to_string_lossy().to_string();
        let Some(stem) = fname.strip_suffix(".npz") else {
            continue;
        };
        let name = format!("legacy-{}", slug(stem));
        let lib = &app.cfg.library;
        if lib.join(format!("{name}.json")).exists() {
            continue;
        }
        let _ = tokio::fs::copy(e.path(), lib.join(format!("{name}.npz"))).await;
        let bvh = app.cfg.legacy_output.join(format!("{stem}.bvh"));
        if bvh.exists() {
            let _ = tokio::fs::copy(&bvh, lib.join(format!("{name}.bvh"))).await;
        }
        let meta = json!({"id": name, "prompt": format!("(eski çıktı) {stem}"), "fps": 30.0, "created": "2026-11-14T01:00:00", "legacy": true});
        let _ = tokio::fs::write(lib.join(format!("{name}.json")), meta.to_string()).await;
        let cmd = json!({"cmd": "convert", "npz": lib.join(format!("{name}.npz")), "view": lib.join(format!("{name}.view.bin"))});
        send_line(&mut w, &cmd).await;
        imported.push(name);
    }
    drop(w);
    app.emit(json!({"type": "library"}));
    Json(json!({"imported": imported})).into_response()
}

/// Headless Blender: BVH -> skinli SOMA karakteri FBX + GLB (doğrulamalı, hata meta'ya yazılır).
async fn export_fbx(State(app): State<Shared>, Path(name): Path<String>) -> Response {
    if !valid_name(&name) {
        return err(StatusCode::BAD_REQUEST, "geçersiz isim");
    }
    let lib = app.cfg.library.clone();
    let (bvh, npz) = (
        lib.join(format!("{name}.bvh")),
        lib.join(format!("{name}.npz")),
    );
    if !bvh.exists() || !npz.exists() {
        return err(StatusCode::NOT_FOUND, "BVH/NPZ yok");
    }
    app.emit(json!({"type": "export", "name": name, "status": "running"}));
    let out = Command::new(&app.cfg.blender)
        .args(["-b", "--factory-startup", "-P"])
        .arg(&app.cfg.blender_script)
        .arg("--")
        .arg("--bvh")
        .arg(&bvh)
        .arg("--npz")
        .arg(&npz)
        .arg("--skin")
        .arg(&app.cfg.skin_npz)
        .arg("--out")
        .arg(lib.join(format!("{name}.fbx")))
        .arg("--glb")
        .arg(lib.join(format!("{name}.glb")))
        .arg("--verify")
        .kill_on_drop(true)
        .output()
        .await;
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            return err(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Blender başlatılamadı: {e}"),
            )
        }
    };
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    let report = text
        .lines()
        .find_map(|l| l.strip_prefix("[k6] REPORT "))
        .and_then(|s| serde_json::from_str::<Value>(s).ok());
    let Some(report) = report else {
        let tail: String = text
            .lines()
            .rev()
            .take(15)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        app.log(format!("[export] {name} BAŞARISIZ:\n{tail}")).await;
        app.emit(json!({"type": "export", "name": name, "status": "failed"}));
        return err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Blender dönüşümü başarısız (log'a bak)",
        );
    };
    let max_err = report["vertex_err_max_m"]
        .as_object()
        .map(|m| m.values().filter_map(|v| v.as_f64()).fold(0.0, f64::max))
        .unwrap_or(f64::NAN);
    let meta_path = lib.join(format!("{name}.json"));
    if let Ok(txt) = tokio::fs::read_to_string(&meta_path).await {
        if let Ok(mut meta) = serde_json::from_str::<Value>(&txt) {
            meta["export"] = json!({"fbx": true, "glb": true, "vertex_err_max_m": max_err, "ok": max_err < 1e-3});
            let _ =
                tokio::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap()).await;
        }
    }
    app.log(format!(
        "[export] {name}: FBX+GLB hazır, en büyük köşe hatası {:.1} µm",
        max_err * 1e6
    ))
    .await;
    app.emit(json!({"type": "export", "name": name, "status": "done"}));
    app.emit(json!({"type": "library"}));
    Json(json!({"ok": true, "vertex_err_max_m": max_err})).into_response()
}

async fn events(State(app): State<Shared>) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = app.events.subscribe();
    let stream =
        BroadcastStream::new(rx).filter_map(|m| m.ok().map(|s| Ok(Event::default().data(s))));
    Sse::new(stream).keep_alive(KeepAlive::default())
}

#[tokio::main]
async fn main() {
    let cfg = Config::from_env();
    std::fs::create_dir_all(&cfg.library).expect("library klasörü oluşturulamadı");
    for (what, p) in [
        ("python", &cfg.python),
        ("worker", &cfg.worker_script),
        ("kimodo repo", &cfg.kimodo_repo),
    ] {
        if !p.exists() {
            eprintln!("UYARI: {what} bulunamadı: {}", p.display());
        }
    }
    let (tx, _) = broadcast::channel(1024);
    let app: Shared = Arc::new(App {
        cfg: cfg.clone(),
        jobs: Mutex::new(vec![]),
        worker: Mutex::new(Worker {
            status: "starting".into(),
            info: json!({}),
            stdin: None,
            busy: None,
            restarts: 0,
            last_rss: None,
            pid: None,
            state_since: now(),
            last_output: now(),
            last_progress: now(),
            job_started: None,
            stage: None,
            stage_detail: json!({}),
            cancelling: None,
        }),
        logs: Mutex::new(VecDeque::new()),
        events: tx,
        restart: Notify::new(),
        counter: Default::default(),
    });
    tokio::spawn(supervisor(app.clone()));

    let router = Router::new()
        .route("/api/status", get(status))
        .route("/api/events", get(events))
        .route("/api/jobs", post(create_job))
        .route("/api/jobs/{id}", delete(cancel_job))
        .route("/api/worker/restart", post(restart_worker))
        .route("/api/library", get(library))
        .route("/api/library/{name}", delete(delete_item).patch(patch_item))
        .route("/api/import-legacy", post(import_legacy))
        .route("/api/library/{name}/export", post(export_fbx))
        .nest_service("/files", ServeDir::new(&cfg.library))
        .fallback_service(ServeDir::new(&cfg.web))
        .with_state(app);

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], cfg.port));
    println!("Kimodo Studio: http://{addr}");
    println!("  kütüphane: {}", cfg.library.display());
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("port açılamadı");
    axum::serve(listener, router).await.unwrap();
}
