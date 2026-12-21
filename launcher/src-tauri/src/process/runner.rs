use super::*;

const MAX_LAUNCHER_LOG_BYTES: u64 = 5 * 1024 * 1024;

fn open_launcher_log(logs: &Path) -> std::io::Result<File> {
    fs::create_dir_all(logs)?;
    let path = logs.join("launcher.log");
    if path
        .metadata()
        .is_ok_and(|meta| meta.len() > MAX_LAUNCHER_LOG_BYTES)
    {
        // Rename replaces the previous backup. If a reader blocks rotation,
        // keep appending to the existing log without losing either file.
        let _ = fs::rename(&path, logs.join("launcher.log.1"));
    }
    OpenOptions::new().create(true).append(true).open(path)
}

/// Warns in Logs before Play / Prepare Shaders when foreign
/// files (such as Victory/ReVictory or LarpCity shader packs) are mixed into
/// VODKA's `shader-replace/` folder.
pub(super) fn warn_foreign_shaders(config: &Config, root: &Path, output: &mut Output) {
    let Some(dir) = crate::pcsetup::resolve_shader_replace_dir(config, root) else {
        return;
    };
    let audit = crate::pcsetup::audit_shader_replace(&dir);
    if audit.foreign_files.is_empty() {
        return;
    }
    let marker = if audit.has_victory_marker {
        " (Victory / ReVictory shader pack detected)"
    } else {
        ""
    };
    output.note(format!(
        "Warning: found {} foreign file(s) in shader-replace{marker}. Foreign shader packs can cause missing pipelines or a black 3D world. Open System → Health → Remove foreign shaders to clean it.",
        audit.foreign_files.len(),
    ));
}

fn warn_shader_pack_mismatch(config: &Config, root: &Path, output: &mut Output) {
    if let Some(detail) = crate::pcsetup::shader_pack_warning(config, root, env!("VODKA_BUILD_ID")) {
        output.note(format!("Warning: {detail}"));
    }
}

pub(super) struct RunReport {
    pub(super) exit: ExitStatus,
    pub(super) pid: u32,
    pub(super) started: u64,
    pub(super) unknown_prepare: bool,
    pub(super) compatibility_mode: bool,
    pub(super) diagnostics: Diagnostics,
}

// Reserve the operation without holding the state mutex across setup, I/O
// or process waits. Early errors and worker completion both release it.
struct Operation(Runner);

impl Status {
    fn starting(kind: Kind) -> Self {
        Self {
            kind,
            active: true,
            message: String::new(),
            done: None,
            total: None,
            failed: false,
            cancelled: false,
            startup_error: None,
            crash: None,
        }
    }
}

impl Operation {
    // Consuming both the guard and status limits the worker to one final event.
    // Keep the slot reserved until that event has been published.
    fn finish(self, mut status: Status, message: String, emit: impl FnOnce(&Status)) {
        status.active = false;
        status.message = message;
        emit(&status);
    }
}

impl Drop for Operation {
    fn drop(&mut self) {
        *self.0.active.lock().unwrap() = Active::default();
    }
}

#[derive(Debug)]
struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Operation canceled")
    }
}
impl std::error::Error for Cancelled {}

/// Ends the attempt as failed if its worker thread panics before ending it,
/// so the report does not show it still running.
struct EndOnPanic {
    history: Arc<Mutex<crate::diagnostics::History>>,
    attempt: u32,
}

impl Drop for EndOnPanic {
    fn drop(&mut self) {
        if thread::panicking() {
            let why = "The launcher stopped this operation after an internal error.";
            self.history
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .end(
                    self.attempt,
                    crate::diagnostics::Outcome::Failed(why.into()),
                );
        }
    }
}

impl Runner {
    fn reserve(&self, kind: Kind) -> Result<Operation> {
        let mut active = self.active.lock().unwrap();
        ensure!(active.kind.is_none(), "An operation is already running");
        *active = Active {
            kind: Some(kind),
            cancelled: false,
        };
        Ok(Operation(self.clone()))
    }

    fn check_cancelled(&self) -> Result<()> {
        ensure!(!self.active.lock().unwrap().cancelled, Cancelled);
        Ok(())
    }

    pub fn busy(&self) -> bool {
        self.active.lock().unwrap().kind.is_some()
    }

    pub fn stop(&self) -> Result<()> {
        let mut active = self.active.lock().unwrap();
        if active.kind.is_some() {
            active.cancelled = true;
        }
        Ok(())
    }

    pub fn start(
        &self,
        app: AppHandle,
        base: &Path,
        config: Config,
        kind: Kind,
        changes: Values,
        quick_play: bool,
    ) -> Result<()> {
        let operation = self.reserve(kind)?;
        // Counted before any check, so an attempt that never started shows too.
        let attempt = self.history.lock().unwrap().begin(kind);
        let mut slot = Some(operation);
        let result = self.launch(
            &mut slot, attempt, app, base, config, kind, changes, quick_play,
        );
        if let Err(error) = &result {
            // Still reserved: no other attempt can begin before this one ends.
            self.end_before_launch(attempt, error);
        }
        drop(slot);
        result
    }

    /// Ends an attempt that stopped before its process ran. A Stop during the
    /// checks is not a failure, so the last failed attempt stays in the report.
    fn end_before_launch(&self, attempt: u32, error: &anyhow::Error) {
        let outcome = if error.is::<Cancelled>() {
            crate::diagnostics::Outcome::Stopped
        } else {
            crate::diagnostics::Outcome::Failed(format!("{error:#}"))
        };
        self.history.lock().unwrap().end(attempt, outcome);
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        slot: &mut Option<Operation>,
        attempt: u32,
        app: AppHandle,
        base: &Path,
        config: Config,
        kind: Kind,
        changes: Values,
        quick_play: bool,
    ) -> Result<()> {
        config.validate()?;
        crate::platform::ready(base)?;
        let mut config = config;
        let ctx = LaunchContext::new(&mut config, kind)?;
        let root = runtime_dir(&config.paths.larp_exe)?;
        let launcher = crate::shortcut::launcher_path(&app)?;
        let installation = crate::instance::lock_runner(&app, &root, &launcher)?;
        let hardware = crate::hardware::detect();
        let vendor = hardware.vendor_id;
        let nvidia = configure_for_vendor(&mut config, kind, vendor)?;
        self.check_cancelled()?;
        let first = planned(&ctx, &config, &root, kind, false)?;
        self.check_cancelled()?;
        let overrides = if kind == Kind::Play {
            let changes = ctx.settings_changes(&config, changes);
            Some(settings::save(&config.paths.data_dir, &changes)?)
        } else {
            None
        };
        self.history
            .lock()
            .unwrap()
            .snapshot(attempt, &config.launch, overrides.as_ref());
        let log = open_launcher_log(&base.join("logs"))?;
        let mut output = Output {
            installation,
            app,
            log,
            history: self.history.clone(),
            status: Status::starting(kind),
            attempt,
        };
        let runner = self.clone();
        let operation = slot.take().expect("start reserved the operation");
        output.message(format!("Starting {}", kind.label()));
        let ends = EndOnPanic {
            history: self.history.clone(),
            attempt,
        };
        thread::spawn(move || {
            // Dropped before the operation is released, even on a panic.
            let _ends = ends;
            output.note(format!(
                "{} • {}",
                kind.label(),
                config.paths.larp_exe.display()
            ));
            if quick_play
                && let Some(warning) = crate::quick_play::pairing_warning(&config.paths.larp_exe)
            {
                output.note(warning);
            }
            for line in crate::diagnostics::startup_gpu_lines(&hardware) {
                output.note(line);
            }
            let result = runner.run(&ctx, first, &config, &root, nvidia, &mut output);
            if kind == Kind::Play
                && config.launch.auto_minimize
                && let Some(window) = output.app.get_webview_window("main")
            {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
            let cancelled = runner.active.lock().unwrap().cancelled;
            // A signal delivery or wait error is a failure even after Stop.
            output.status.cancelled =
                cancelled && result.as_ref().err().is_none_or(|e| e.is::<Cancelled>());
            let message = if output.status.cancelled {
                if kind == Kind::Play {
                    "Game stopped".into()
                } else {
                    "Operation canceled".into()
                }
            } else {
                match result {
                    Ok(report)
                        if crate::platform::WRAPPED
                            && kind == Kind::Shaders
                            && report.diagnostics.preparation.cache_error =>
                    {
                        output.status.failed = true;
                        report
                            .diagnostics
                            .preparation
                            .outcome(&config.launch.prepare_mode)
                            .1
                    }
                    Ok(report) if report.exit.success() && report.compatibility_mode => {
                        "Shader translation finished in compatibility mode".into()
                    }
                    Ok(report)
                        if kind == Kind::Shaders
                            && report.exit.success()
                            && crate::platform::WRAPPED =>
                    {
                        let (failed, message) = report
                            .diagnostics
                            .preparation
                            .outcome(&config.launch.prepare_mode);
                        output.status.failed = failed;
                        message
                    }
                    Ok(report)
                        if (report.exit.success()
                            && report.diagnostics.preparation.incomplete())
                            || (report.exit.code() == Some(1)
                                && report.diagnostics.preparation.cache_error) =>
                    {
                        output.status.failed = true;
                        if let Some(total) = report.diagnostics.preparation.no_shaders {
                            output.status.done = Some(total);
                            output.status.total = Some(total);
                        }
                        "Shader preparation incomplete".into()
                    }
                    Ok(report) if report.exit.success() => format!("{} finished", kind.label()),
                    Ok(report) if kind == Kind::Profile && report.exit.code() == Some(3) => {
                        "NVIDIA shader profile needs no changes".into()
                    }
                    Ok(report) => {
                        output.status.failed = true;
                        if kind == Kind::Profile && report.exit.code() == Some(2) {
                            "NVIDIA shader profile requires administrator rights".into()
                        } else {
                            let (message, startup_error, crash) =
                                diagnose_exit(kind, &report, &root, &config.paths.data_dir, vendor);
                            output.status.startup_error = startup_error;
                            output.status.crash = crash;
                            if let Some(hint) =
                                report.diagnostics.archive_hint(kind, report.exit.code())
                            {
                                output.note(message);
                                hint.to_owned()
                            } else {
                                message
                            }
                        }
                    }
                    Err(error) => {
                        output.status.failed = true;
                        format!("{error:#}")
                    }
                }
            };
            output.note(&message);
            let outcome = if output.status.cancelled {
                crate::diagnostics::Outcome::Stopped
            } else if output.status.failed {
                crate::diagnostics::Outcome::Failed(message.clone())
            } else {
                crate::diagnostics::Outcome::Finished
            };
            output.history.lock().unwrap().end(attempt, outcome);
            operation.finish(output.status, message, |status| {
                let _ = output.app.emit("process-status", status);
            });
        });
        Ok(())
    }

    fn run(
        &self,
        ctx: &LaunchContext,
        mut first: Command,
        config: &Config,
        root: &Path,
        nvidia: bool,
        output: &mut Output,
    ) -> Result<RunReport> {
        let kind = output.status.kind;
        if apply_truekeys_compat(
            &mut first,
            kind,
            &config.paths.game_dir,
            ctx.mouse_override().as_deref(),
        ) {
            output.note(
                "TrueKeys files detected. Selected game-window mouse input for this launch (LARP_MOUSE_RAW_THREAD=0).",
            );
            output
                .history
                .lock()
                .unwrap()
                .adjusted(output.attempt, "LARP_MOUSE_RAW_THREAD=0 (TrueKeys)");
        }
        if matches!(kind, Kind::Play | Kind::Shaders) {
            crate::pcsetup::repair_bundled_promoted_sidecars(config, root);
            warn_foreign_shaders(config, root, output);
            warn_shader_pack_mismatch(config, root, output);
        }
        if kind == Kind::Play {
            let bindings = &config.paths.bindings;
            if !bindings.as_os_str().is_empty() && !bindings.exists() {
                output.note(format!(
                    "Saved key bindings file {} is missing. Using default bindings location.",
                    bindings.display()
                ));
            }
            if nvidia {
                ensure_nvprofile(&config.paths.larp_exe, root, output);
            }
        }
        let report = self.execute(
            first,
            output,
            kind == Kind::Play && config.launch.auto_minimize,
        )?;
        if kind == Kind::Profile
            && report.exit.code() == Some(2)
            && !self.active.lock().unwrap().cancelled
        {
            output.message("Applying NVIDIA shader profile (UAC prompt)…");
            if run_nvprofile_elevated(&config.paths.larp_exe, root) {
                let recheck = planned(ctx, config, root, kind, false)?;
                return self.execute(recheck, output, false);
            }
        }
        if self.should_translate(kind, &report, &config.launch.prepare_mode)? {
            output.status.done = None;
            output.status.total = None;
            output.message("Translating shaders in compatibility mode");
            output.note("This runtime uses translate. Compatibility mode may leave the gameplay cache unchanged.");
            self.check_cancelled()?;
            let fallback = planned(ctx, config, root, kind, true)?;
            let mut report = self.execute(fallback, output, false)?;
            report.compatibility_mode = true;
            return Ok(report);
        }
        Ok(report)
    }

    pub(super) fn should_translate(
        &self,
        kind: Kind,
        report: &RunReport,
        mode: &str,
    ) -> Result<bool> {
        if kind != Kind::Shaders || report.exit.success() || self.active.lock().unwrap().cancelled {
            return Ok(false);
        }
        if report.diagnostics.preparation.console_rejected {
            anyhow::bail!(
                "The selected vodka.exe is from an older release that does not support --console. Choose the bundled vodka.exe in Settings → Launcher → Folders → VODKA core."
            );
        }
        if report.unknown_prepare {
            ensure!(
                mode != "balanced",
                "Balanced requires a newer VODKA core. Update or choose Fast or Full."
            );
        }
        Ok(report.unknown_prepare)
    }

    fn execute(
        &self,
        command: Command,
        output: &mut Output,
        minimize_window: bool,
    ) -> Result<RunReport> {
        self.check_cancelled()?;
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut running = crate::platform::RunningChild::spawn(command, &mut output.installation)?;
        // The Unix wrapper's PID cannot identify a guest crash record.
        let pid = if !crate::platform::WRAPPED {
            running.child.id()
        } else {
            0
        };
        let stdout = running.child.stdout.take().unwrap();
        let stderr = running.child.stderr.take().unwrap();

        if output.status.kind == Kind::Play {
            output.message(if !crate::platform::WRAPPED {
                "Game running"
            } else {
                "Starting the Linux runner"
            });
            if !crate::platform::WRAPPED
                && minimize_window
                && let Some(window) = output.app.get_webview_window("main")
            {
                let _ = window.minimize();
            }
        } else if output.status.kind == Kind::Profile {
            output.message("Applying NVIDIA shader profile");
        } else if !output.status.message.starts_with("Translating") {
            output.message("Preparing shaders");
        }
        let (send, receive) = mpsc::sync_channel(256);
        let error_send = send.clone();
        thread::spawn(move || read_lines(stdout, "stdout", send));
        thread::spawn(move || read_lines(stderr, "stderr", error_send));
        let mut unknown_prepare = false;
        let mut diagnostics = Diagnostics::default();
        let mut guest_started = false;
        let mut log_file: Option<PathBuf> = None;
        let mut exit = None;
        let mut disconnected = false;
        let mut exited_at = None;
        while exit.is_none() || !disconnected {
            let mut lines = Vec::new();
            match receive.recv_timeout(Duration::from_millis(60)) {
                Ok(line) => lines.push(line),
                Err(mpsc::RecvTimeoutError::Disconnected) => disconnected = true,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            for _ in 0..255 {
                match receive.try_recv() {
                    Ok(line) => lines.push(line),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
            let mut update = None;
            for line in &lines {
                let lower = line.text.to_ascii_lowercase();
                if crate::platform::WRAPPED
                    && !guest_started
                    && output.status.kind == Kind::Play
                    && (lower.contains("larp_gpu::") || lower.contains("larp_loader::"))
                {
                    guest_started = true;
                    output.message("Game running");
                    if minimize_window && let Some(window) = output.app.get_webview_window("main") {
                        let _ = window.minimize();
                    }
                }
                diagnostics.observe(output.status.kind, line, &lower);
                if crate::platform::WRAPPED && output.status.kind == Kind::Shaders {
                    if log_file.is_none()
                        && let Some(path) = line.text.strip_prefix("VODKA log: ")
                    {
                        let trimmed = path.trim();
                        if !trimmed.is_empty() {
                            log_file = Some(PathBuf::from(trimmed));
                        }
                    }
                    diagnostics.preparation.combined(line);
                }
                unknown_prepare |= unsupported_preparation(&lower);
                if output.status.kind == Kind::Shaders {
                    if let Some((done, total)) = progress(&line.text) {
                        output.status.done = Some(done);
                        output.status.total = Some(total);
                        update = Some(line.text.clone());
                    } else if lower.starts_with("containers ") || lower.starts_with("programs ") {
                        update = Some(line.text.clone());
                    }
                }
            }
            if !lines.is_empty() {
                output.lines(&lines);
            }
            if let Some(message) = update {
                output.message(message);
            }
            if exit.is_none() {
                let cancelled = self.active.lock().unwrap().cancelled;
                exit = match running.poll(cancelled) {
                    Ok(status) => status,
                    Err(error) => {
                        // A failed signal must surface promptly. Keep a reaper
                        // even when the runner outlives the operation.
                        thread::spawn(move || {
                            let _ = running.child.wait();
                        });
                        return Err(error);
                    }
                };
                if exit.is_some() {
                    output.installation.reaped();
                    exited_at = Some(Instant::now());
                }
            }
            if lines.is_empty()
                && exited_at.is_some_and(|time| time.elapsed() > Duration::from_secs(1))
            {
                break;
            }
            if disconnected && exit.is_none() {
                thread::sleep(Duration::from_millis(60));
            }
        }
        if crate::platform::WRAPPED
            && output.status.kind == Kind::Shaders
            && let Some(path) = log_file.as_deref()
        {
            diagnostics.preparation.observe_log_file(path, started);
        }
        Ok(RunReport {
            exit: exit.unwrap(),
            pid,
            started,
            unknown_prepare,
            compatibility_mode: false,
            diagnostics,
        })
    }
}

#[test]
fn oversized_launcher_log_replaces_the_previous_backup_before_append() {
    let temp = tempfile::tempdir().unwrap();
    let logs = temp.path().join("logs");
    fs::create_dir(&logs).unwrap();
    File::create(logs.join("launcher.log"))
        .unwrap()
        .set_len(MAX_LAUNCHER_LOG_BYTES + 1)
        .unwrap();
    let backup = logs.join("launcher.log.1");
    fs::write(&backup, b"previous backup").unwrap();
    open_launcher_log(&logs)
        .unwrap()
        .write_all(b"new session")
        .unwrap();
    assert_eq!(
        fs::metadata(backup).unwrap().len(),
        MAX_LAUNCHER_LOG_BYTES + 1
    );
    assert_eq!(fs::read(logs.join("launcher.log")).unwrap(), b"new session");
}

#[test]
fn launcher_log_at_or_below_the_limit_is_preserved() {
    let temp = tempfile::tempdir().unwrap();
    let logs = temp.path();
    for size in [1, MAX_LAUNCHER_LOG_BYTES] {
        File::create(logs.join("launcher.log"))
            .unwrap()
            .set_len(size)
            .unwrap();
        open_launcher_log(logs).unwrap().write_all(b"!").unwrap();
        assert_eq!(
            fs::metadata(logs.join("launcher.log")).unwrap().len(),
            size + 1
        );
        assert!(!logs.join("launcher.log.1").exists());
    }
}

#[test]
fn failed_rotation_still_appends_to_the_launcher_log() {
    let temp = tempfile::tempdir().unwrap();
    let logs = temp.path();
    File::create(logs.join("launcher.log"))
        .unwrap()
        .set_len(MAX_LAUNCHER_LOG_BYTES + 1)
        .unwrap();
    fs::create_dir(logs.join("launcher.log.1")).unwrap();
    open_launcher_log(logs).unwrap().write_all(b"!").unwrap();
    assert_eq!(
        fs::metadata(logs.join("launcher.log")).unwrap().len(),
        MAX_LAUNCHER_LOG_BYTES + 2
    );
}

#[test]
fn a_cancelled_reservation_does_not_cancel_the_next_operation() {
    let runner = Runner::default();
    let guard = runner.reserve(Kind::Shaders).unwrap();
    assert!(runner.reserve(Kind::Play).is_err());
    runner.stop().unwrap();
    assert!(runner.check_cancelled().is_err());
    assert!(runner.busy());
    drop(guard);
    runner.stop().unwrap();
    let _next = runner.reserve(Kind::Play).unwrap();
    assert!(runner.check_cancelled().is_ok());
}

#[test]
fn a_stop_during_the_checks_keeps_the_last_failed_attempt() {
    let temp = tempfile::tempdir().unwrap();
    let runner = Runner::default();
    let report = |runner: &Runner| {
        let history = runner.history.lock().unwrap();
        crate::diagnostics::report_for_tests(&Config::default(), temp.path(), &history)
    };
    let mut launch = Config::default().launch;
    launch.console = "series-x".into();
    {
        let mut history = runner.history.lock().unwrap();
        let first = history.begin(Kind::Play);
        history.snapshot(first, &launch, None);
        let crashed = "The graphics driver stopped responding.".into();
        history.end(first, crate::diagnostics::Outcome::Failed(crashed));
    }

    // Stop lands while the next Play is still being checked.
    let operation = runner.reserve(Kind::Play).unwrap();
    let second = runner.history.lock().unwrap().begin(Kind::Play);
    runner.stop().unwrap();
    runner.end_before_launch(second, &runner.check_cancelled().unwrap_err());
    drop(operation);
    let text = report(&runner);
    assert!(text.contains("Latest attempt: #2 Play, started "));
    assert!(text.contains(", stopped from the launcher\n"));
    assert!(text.contains("Last failed attempt: #1 Play, "));
    assert!(text.contains("failed: The graphics driver stopped responding.\n"));
    assert!(text.contains("  Launch settings: as current except console=\"series-x\"\n"));

    // A real error before the process starts is still a failure.
    let operation = runner.reserve(Kind::Play).unwrap();
    let third = runner.history.lock().unwrap().begin(Kind::Play);
    runner.end_before_launch(third, &anyhow::anyhow!("Saving settings: denied"));
    drop(operation);
    let text = report(&runner);
    assert!(text.contains(", failed: Saving settings: denied\n"));
    assert!(text.contains("Latest attempt: #3 Play, ") && !text.contains("#1 Play"));
}

#[test]
fn a_worker_panic_ends_its_attempt_as_failed() {
    let temp = tempfile::tempdir().unwrap();
    let runner = Runner::default();
    let attempt = runner.history.lock().unwrap().begin(Kind::Play);
    // A worker that ends normally leaves the outcome to its own end.
    drop(EndOnPanic {
        history: runner.history.clone(),
        attempt,
    });
    let ends = EndOnPanic {
        history: runner.history.clone(),
        attempt,
    };
    let worker = thread::spawn(move || {
        let _ends = ends;
        panic!("worker bug");
    });
    assert!(worker.join().is_err());
    // The panic ended it; a later end does not change that.
    let later = crate::diagnostics::Outcome::Finished;
    runner.history.lock().unwrap().end(attempt, later);
    let history = runner.history.lock().unwrap();
    let text = crate::diagnostics::report_for_tests(&Config::default(), temp.path(), &history);
    let failed = ", failed: The launcher stopped this operation after an internal error.\n";
    assert!(text.contains("Latest attempt: #1 Play, ") && text.contains(failed));
    assert!(!text.contains("still running") && !text.contains(", finished"));
}

#[test]
fn terminal_event_precedes_release_even_after_stop() {
    let runner = Runner::default();
    for cancelled in [false, true] {
        let guard = runner.reserve(Kind::Play).unwrap();
        let mut status = Status::starting(Kind::Play);
        if cancelled {
            runner.stop().unwrap();
        }
        status.cancelled = runner.active.lock().unwrap().cancelled;
        let mut events = Vec::new();
        guard.finish(status, "finished".into(), |s| {
            assert!(runner.busy());
            assert!(runner.reserve(Kind::Shaders).is_err());
            events.push(serde_json::to_value(s).unwrap());
        });
        assert!(!runner.busy());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["active"], false);
        assert_eq!(events[0]["cancelled"], cancelled);
        assert_eq!(events[0]["message"], "finished");
    }
}
