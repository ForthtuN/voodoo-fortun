//! A local, opt-in report. Never send logs, paths or settings in the issue URL.
mod redact;
#[cfg(test)]
mod tests;

use crate::{
    Config, Launcher, Reply, budget, config, hardware,
    process::{self, Kind, Line, crash::Crash},
    runtimes, settings, updater,
};
use redact::Redactor;
use serde::Serialize;
use std::{
    collections::VecDeque,
    fmt::Write,
    path::Path,
    time::{Duration, Instant},
};
use tauri::{State, async_runtime};

// The repository disables blank issues. Use the bug form's actual field IDs.
pub(crate) const ISSUE_URL: &str = concat!(
    "https://github.com/skuza-oss/vodka/issues/new?template=bug_report.yml",
    "&title=The%20game%20closed%20unexpectedly",
    "&what=The%20game%20closed%20unexpectedly.%20See%20diagnostics%20below.",
    "&logs=Review%20and%20paste%20the%20copied%20diagnostics%20here."
);

const MAX_LINES: usize = 100;
const MAX_LINE_BYTES: usize = 4096;
const SOURCE_BYTES: usize = 12 * 1024;
const REPORT_BYTES: usize = 48 * 1024;
// A snapshot holds allow-listed choices only. Cap it anyway.
const SNAPSHOT_BYTES: usize = 4 * 1024;
// "-- attempt #4294967295 --" and its newline.
const MARKER_BYTES: usize = 32;
const UNKNOWN: &str = "unknown";

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Category {
    Launcher,
    Game,
    Shaders,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Level {
    Info,
    Warn,
    Error,
}

// Keep stdout/stderr for older clients. Category identifies the product source.
#[derive(Clone, Serialize)]
pub(crate) struct LogEvent<'a> {
    #[serde(flatten)]
    line: &'a Line,
    category: Category,
    level: Level,
}

impl<'a> LogEvent<'a> {
    pub(crate) fn new(line: &'a Line, kind: Kind, failed: bool) -> Self {
        let text = line.text.trim_start();
        let trace = text
            .split_once(' ')
            .filter(|(stamp, _)| {
                stamp.ends_with('Z') && stamp.starts_with(|c: char| c.is_ascii_digit())
            })
            .map_or(text, |(_, rest)| rest.trim_start());
        let mut fields = trace.split_whitespace();
        let first = fields.next().unwrap_or("").trim_matches(['[', ']', ':']);
        let target = fields.next().unwrap_or("");
        let category = if line.source == "launcher" || kind == Kind::Profile {
            Category::Launcher
        } else if kind == Kind::Shaders
            || matches!(
                first,
                "PROGRESS" | "programs" | "containers" | "DXIL" | "replaced"
            )
            || target.starts_with("larp_shader")
            || target.starts_with("larp_gpu::shader")
            || target.starts_with("larp_gpu::pipeline")
        {
            Category::Shaders
        } else {
            Category::Game
        };
        // Tracing sends informational messages to stderr as well.
        let level = if failed
            || first.eq_ignore_ascii_case("error")
            || first.eq_ignore_ascii_case("fatal")
            || text.contains("panicked at ")
            || text.starts_with("Reading process output:")
            || text.starts_with("LLVM ERROR:")
            || text.starts_with("larp: unhandled exception ")
            || text.starts_with("larp: host GPU failure:")
            || text.starts_with("larp: windows commit limit reached")
            || text.starts_with("larp: unimplemented import ")
        {
            Level::Error
        } else if first.eq_ignore_ascii_case("warn")
            || first.eq_ignore_ascii_case("warning")
            || text.starts_with("larp: first-chance exception ")
            || (line.source == "launcher"
                && (text.starts_with("Skipped ") || text.contains(" is missing.")))
        {
            Level::Warn
        } else {
            Level::Info
        };
        Self {
            line,
            category,
            level,
        }
    }
}

/// How an attempt ended, as its Play card or status line said.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Outcome {
    Running,
    Finished,
    Stopped,
    Failed(String),
}

/// One Play, Prepare Shaders or NVIDIA profile operation of this launcher
/// session, with the choices it was started with.
#[derive(Clone, Debug)]
struct Attempt {
    number: u32,
    kind: Kind,
    started: Instant,
    ended: Option<Instant>,
    /// Allow-listed launch choices after the launcher's own adjustments.
    launch: Option<String>,
    /// Saved game overrides as written for a Play.
    overrides: Option<String>,
    /// Changes the launcher made to this launch alone.
    adjusted: Vec<&'static str>,
    outcome: Outcome,
}

// launcher.log combines sessions and loses the operation kind. Retain bounded
// tails at the event producer so a busy source cannot evict another's errors.
// Each line keeps the attempt it belongs to. Only the latest attempt and the
// last failed one keep their choices.
#[derive(Clone, Default)]
pub(crate) struct History {
    lines: [VecDeque<(u32, String)>; 3],
    crash: Option<(u32, Crash)>,
    attempts: u32,
    latest: Option<Attempt>,
    failed: Option<Attempt>,
}

impl History {
    /// The last Play crash and the attempt it ended (0 before any attempt).
    pub(crate) fn last_crash(&self) -> Option<(u32, &Crash)> {
        self.crash.as_ref().map(|(n, crash)| (*n, crash))
    }

    /// Starts the next attempt before any check that can fail.
    pub(crate) fn begin(&mut self, kind: Kind) -> u32 {
        self.attempts += 1;
        self.latest = Some(Attempt {
            number: self.attempts,
            kind,
            started: Instant::now(),
            ended: None,
            launch: None,
            overrides: None,
            adjusted: Vec::new(),
            outcome: Outcome::Running,
        });
        self.attempts
    }

    fn current(&mut self, number: u32) -> Option<&mut Attempt> {
        self.latest.as_mut().filter(|a| a.number == number)
    }

    /// The choices the attempt runs with: `launch` after the launcher's
    /// vendor adjustments, `overrides` as saved for a Play.
    pub(crate) fn snapshot(
        &mut self,
        number: u32,
        launch: &config::LaunchOptions,
        overrides: Option<&settings::Values>,
    ) {
        let launch = snapshot_text(&launch_choices(launch));
        let overrides = overrides.and_then(|o| serde_json::to_string(o).ok());
        if let Some(attempt) = self.current(number) {
            attempt.launch = Some(launch);
            attempt.overrides = overrides.as_deref().map(snapshot_text);
        }
    }

    /// A change the launcher made to the running attempt alone.
    pub(crate) fn adjusted(&mut self, number: u32, change: &'static str) {
        if let Some(attempt) = self.current(number) {
            attempt.adjusted.push(change);
        }
    }

    /// Ends the attempt, once: a later end leaves it as it ended. A failed
    /// one is kept until the next failure.
    pub(crate) fn end(&mut self, number: u32, outcome: Outcome) {
        let Some(attempt) = self.current(number).filter(|a| a.ended.is_none()) else {
            return;
        };
        attempt.ended = Some(Instant::now());
        attempt.outcome = match outcome {
            Outcome::Failed(why) => Outcome::Failed(snapshot_text(&why)),
            outcome => outcome,
        };
        if matches!(attempt.outcome, Outcome::Failed(_)) {
            self.failed = Some(attempt.clone());
        }
    }

    /// Keeps the lines of `attempt` (0 for lines outside any attempt).
    pub(crate) fn record(&mut self, attempt: u32, events: &[LogEvent<'_>], crash: Option<&Crash>) {
        if let Some(crash) = crash {
            self.crash = Some((attempt, crash.clone()));
        }
        for event in events {
            let lines = &mut self.lines[event.category as usize];
            if lines.len() == MAX_LINES {
                lines.pop_front();
            }
            let line = event.line;
            let text = if line.text.len() > MAX_LINE_BYTES {
                "[oversized line omitted]"
            } else {
                &line.text
            };
            lines.push_back((attempt, format!("[{}] {text}", line.source)));
        }
    }

    fn append_attempts(&self, report: &mut String, scrub: &Redactor, current: &Current) {
        if self.attempts == 0 {
            return;
        }
        let _ = writeln!(report, "Attempts (current session): {}", self.attempts);
        let now = Instant::now();
        let latest = self.latest.iter().map(|a| ("Latest attempt", a));
        let failed = self.failed.iter().map(|a| ("Last failed attempt", a));
        for (title, attempt) in latest.chain(
            failed.filter(|(_, f)| self.latest.as_ref().is_none_or(|l| l.number != f.number)),
        ) {
            attempt.write(report, title, scrub, current, now);
        }
    }

    fn append_logs(&self, report: &mut String, scrub: &Redactor, count: usize) {
        for (name, lines) in ["Launcher", "Game", "Shaders"].into_iter().zip(&self.lines) {
            let _ = writeln!(report, "\n{name} (current session)");
            let mut remaining = SOURCE_BYTES;
            let mut tail = Vec::new();
            let mut newer = None;
            for (attempt, text) in lines.iter().rev().take(count.min(MAX_LINES)) {
                let line = scrub.line(text);
                // Each run of lines from one attempt starts with a marker.
                let marker = if *attempt != 0 && newer != Some(*attempt) {
                    MARKER_BYTES
                } else {
                    0
                };
                if line.len() + 1 + marker > remaining {
                    break;
                }
                remaining -= line.len() + 1 + marker;
                newer = Some(*attempt);
                tail.push((*attempt, line));
            }
            let mut shown = None;
            for (attempt, line) in tail.iter().rev() {
                if *attempt != 0 && shown != Some(*attempt) {
                    let _ = writeln!(report, "-- attempt #{attempt} --");
                }
                shown = Some(*attempt);
                let _ = writeln!(report, "{line}");
            }
        }
    }
}

/// The current choices a snapshot is compared with, when they are valid.
struct Current {
    launch: Option<String>,
    overrides: Option<String>,
}

impl Attempt {
    fn write(
        &self,
        report: &mut String,
        title: &str,
        scrub: &Redactor,
        current: &Current,
        now: Instant,
    ) {
        let ago = elapsed(now.saturating_duration_since(self.started));
        let _ = write!(
            report,
            "{title}: #{} {}, started {ago} before this report",
            self.number,
            self.kind.label()
        );
        if let Some(ended) = self.ended {
            let _ = write!(
                report,
                ", ran {}",
                elapsed(ended.saturating_duration_since(self.started))
            );
        }
        let _ = match &self.outcome {
            Outcome::Running => writeln!(report, ", still running"),
            Outcome::Finished => writeln!(report, ", finished"),
            Outcome::Stopped => writeln!(report, ", stopped from the launcher"),
            Outcome::Failed(why) => writeln!(report, ", failed: {}", scrub.line(why)),
        };
        let rows = [
            ("Launch settings", &self.launch, &current.launch),
            ("Game overrides", &self.overrides, &current.overrides),
        ];
        // Only Play writes game overrides.
        let shown = if self.kind == Kind::Play { 2 } else { 1 };
        for (name, value, now) in rows.into_iter().take(shown) {
            let text = match value {
                Some(value) => scrub.line(&compare(value, now.as_deref())),
                None => "unavailable".to_owned(),
            };
            let _ = writeln!(report, "  {name}: {text}");
        }
        if !self.adjusted.is_empty() {
            let _ = writeln!(
                report,
                "  Adjusted for this launch: {}",
                self.adjusted.join(", ")
            );
        }
    }
}

/// A snapshot as its differences from the current choices, or whole when
/// those are unavailable.
fn compare(then: &str, now: Option<&str>) -> String {
    use serde_json::Value;
    let Some(now) = now else {
        return then.to_owned();
    };
    let (Ok(Value::Object(then_map)), Ok(Value::Object(now_map))) =
        (serde_json::from_str(then), serde_json::from_str(now))
    else {
        return then.to_owned();
    };
    let mut changes: Vec<_> = then_map
        .iter()
        .filter(|(key, value)| now_map.get(*key) != Some(value))
        .map(|(key, value)| format!("{key}={value}"))
        .collect();
    changes.extend(
        now_map
            .keys()
            .filter(|key| !then_map.contains_key(*key))
            .map(|key| format!("{key} not set")),
    );
    if changes.is_empty() {
        "same as current".to_owned()
    } else {
        format!("as current except {}", changes.join(", "))
    }
}

fn elapsed(time: Duration) -> String {
    match time.as_secs() {
        s @ 0..60 => format!("{s} s"),
        s @ 60..3600 => format!("{} min", s / 60),
        s => format!("{} h {:02} min", s / 3600, s / 60 % 60),
    }
}

fn snapshot_text(text: &str) -> String {
    if text.len() <= SNAPSHOT_BYTES {
        return text.to_owned();
    }
    format!(
        "{} [truncated]",
        &text[..text.floor_char_boundary(SNAPSHOT_BYTES)]
    )
}

fn launch_choices(opt: &config::LaunchOptions) -> String {
    serde_json::Value::Object(launch_values(opt)).to_string()
}

/// The launch choices a report may show. Never add paths or free text.
fn launch_values(opt: &config::LaunchOptions) -> serde_json::Map<String, serde_json::Value> {
    let serde_json::Value::Object(values) = serde_json::json!({
        "console": opt.console, "resolution": opt.resolution, "rt": opt.rt,
        "dlssPreset": opt.dlss_preset, "dlssInt8": opt.dlss_int8,
        "useMfgUnlocker": opt.use_mfg_unlocker, "asyncCompute": opt.async_compute,
        "disableNativeMods": opt.disable_native_mods, "prepareMode": opt.prepare_mode,
        "lazyPipelines": opt.lazy_pipelines, "gpuCrashDiagnostics": opt.gpu_crash_diagnostics,
        "vsync": opt.vsync, "allowTearing": opt.allow_tearing, "ultrawide": opt.ultrawide,
        "mipBias": opt.mip_bias, "streamBudget": opt.stream_budget, "cardBudget": opt.card_budget,
        "keptMipsMb": opt.kept_mips_mb, "subrenderWorkers": opt.subrender_workers,
    }) else {
        unreachable!("an object literal")
    };
    values
}

/// The report Copy diagnostics builds, on a fixed test machine.
#[cfg(test)]
pub(crate) fn report_for_tests(config: &Config, base: &Path, history: &History) -> String {
    report(config, base, history, 40, &tests::hardware_fixture())
}

#[tauri::command]
pub(crate) async fn build_diagnostics(
    state: State<'_, Launcher>,
    config: Config,
    lines_per_source: Option<usize>,
) -> Reply<String> {
    let base = state.base.clone();
    let history = state.runner.history.lock().unwrap().clone();
    async_runtime::spawn_blocking(move || {
        report(
            &config,
            &base,
            &history,
            lines_per_source.unwrap_or(40),
            &hardware::for_diagnostics(),
        )
    })
    .await
    .map_err(|_| "Could not build diagnostics.".to_owned())
}

fn runtime_version<'a>(build: Option<&str>, launcher_build: &str, version: &'a str) -> &'a str {
    // Only a paired release stamp identifies the runtime's release version.
    if build == Some(launcher_build) && launcher_build != "dev" {
        version
    } else {
        UNKNOWN
    }
}

pub(crate) fn startup_gpu_lines(hw: &hardware::Hardware) -> Vec<String> {
    gpu_lines(hw, None)
}

fn gpu_lines(hw: &hardware::Hardware, scrub: Option<&Redactor>) -> Vec<String> {
    let stamp =
        |label: &str, name: &str, arch: &str, vram: Option<usize>, version: Option<&str>| {
            let name = scrub.map_or_else(|| name.replace(['\r', '\n'], " "), |s| s.line(name));
            let memory = vram.map_or_else(|| UNKNOWN.to_owned(), |v| (v >> 20).to_string());
            let driver = version.unwrap_or(UNKNOWN);
            let sep = if scrub.is_some() { "\n" } else { " | " };
            format!(
                "{label}: {name}{sep}Arch: {arch}{sep}VRAM (MiB): {memory}{sep}Driver: {driver}"
            )
        };
    let mut lines = vec![stamp(
        "GPU",
        hw.gpu.as_deref().unwrap_or(UNKNOWN),
        &hw.arch,
        hw.vram_bytes,
        hw.driver_version.as_deref().or(hw.driver.as_deref()),
    )];
    for card in &hw.additional_adapters {
        lines.push(stamp(
            "Additional GPU",
            &card.gpu,
            &hardware::architecture(Some(&card.gpu)),
            Some(card.vram_bytes),
            card.driver_version.as_deref(),
        ));
    }
    lines
}

fn report(
    config: &Config,
    base: &Path,
    history: &History,
    count: usize,
    hw: &hardware::Hardware,
) -> String {
    let scrub = Redactor::new(&config.paths, base);
    let exe = &config.paths.larp_exe;
    let root = process::runtime_dir(exe).ok();
    let build = root.as_ref().and_then(|_| updater::installed_build_id(exe));
    let launcher_build = env!("VODKA_BUILD_ID");
    let version = updater::CURRENT_VERSION;
    let runtime = runtime_version(build.as_deref(), launcher_build, version);
    let mut text = format!(
        "VODKA diagnostics\nLauncher {version} (build {launcher_build})\nRuntime {runtime} (build {})\n\
         OS: {}\n{}\nLogical cores: {}\n",
        build.as_deref().unwrap_or(UNKNOWN),
        scrub.line(&hw.os),
        gpu_lines(hw, Some(&scrub)).join("\n"),
        hw.logical_cores,
    );
    // Never serialize Config or free-form paths. Launch choice strings must
    // pass the same allow-lists as Play. settings::load returns known choices.
    let data = &config.paths.data_dir;
    let saved = data
        .is_absolute()
        .then(|| settings::load(data).ok())
        .flatten();
    let valid = config.validate().is_ok();
    if valid {
        let opt = &config.launch;
        let fit = budget::evaluate_config_fit(
            hw,
            config,
            saved.as_ref().unwrap_or(&settings::Values::new()),
        );
        if fit.verdict != "fits" {
            let mut active = Vec::new();
            for segment in &fit.segments {
                let key = segment.id;
                let value = match key {
                    "console" => Some(&opt.console),
                    "resolution" => Some(&opt.resolution),
                    _ => saved.as_ref().and_then(|s| s.get(key)),
                };
                #[cfg(target_os = "linux")]
                let value = config.linux.pins.get(key).or(value);
                active.push(match value.map_or("default", String::as_str) {
                    "on" => key.to_owned(),
                    value => format!("{key}={value}"),
                });
            }
            if fit.flagged_controls.contains(&"dlssPreset") {
                active.push(format!("dlss_preset={}", opt.dlss_preset));
            }
            if fit.flagged_controls.contains(&"dlssInt8") {
                active.push(format!("dlss_int8={}", opt.dlss_int8));
            }
            let memory = format!(
                "est. {:.1} / {:.1} GB usable on {:.1} GB",
                fit.estimated_gb, fit.budget_gb, fit.total_vram_gb
            );
            let _ = writeln!(
                text,
                "Config fit: {} ({memory} {}; active: {})",
                fit.verdict,
                fit.arch,
                active.join(", ")
            );
        }
        let mut launch = serde_json::Map::new();
        launch.insert("configFit".into(), serde_json::json!(fit));
        launch.extend(launch_values(opt));
        let _ = writeln!(
            text,
            "Current launch settings: {}",
            serde_json::Value::Object(launch)
        );
    } else {
        text.push_str("Current launch settings: unavailable\n");
    }
    let saved = saved.and_then(|values| serde_json::to_string(&values).ok());
    let _ = writeln!(
        text,
        "Saved game overrides: {}",
        saved.as_deref().unwrap_or(UNKNOWN)
    );
    let current = Current {
        launch: valid.then(|| snapshot_text(&launch_choices(&config.launch))),
        overrides: saved.as_deref().map(snapshot_text),
    };
    text.push_str("Runtime verification:\n");
    if let Some(root) = root {
        for status in runtimes::list(Some(&root)) {
            let _ = writeln!(text, "{}", status.verification());
        }
    } else {
        text.push_str("unavailable\n");
    }
    let crash = history
        .last_crash()
        .and_then(|(n, c)| Some((n, serde_json::to_string(c).ok()?)));
    let attempt = crash
        .as_ref()
        .filter(|(n, _)| *n != 0)
        .map_or_else(String::new, |(n, _)| format!(", attempt #{n}"));
    let _ = writeln!(
        text,
        "Last Play failure (current session{attempt}): {}",
        crash
            .map(|(_, c)| scrub.line(&c))
            .as_deref()
            .unwrap_or("none")
    );
    history.append_attempts(&mut text, &scrub, &current);
    history.append_logs(&mut text, &scrub, count);
    text.truncate(text.floor_char_boundary(REPORT_BYTES));
    text
}
