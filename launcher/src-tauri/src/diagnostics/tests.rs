use super::*;
use std::fs;

pub(super) fn hardware_fixture() -> hardware::Hardware {
    hardware::Hardware {
        arch: "unknown".into(),
        os: "Test OS".into(),
        driver: Some("UMD 32.0.15.7216".into()),
        driver_version: None,
        additional_adapters: vec![],
        gpu: Some("Test GPU".into()),
        vendor_id: None,
        vram_bytes: Some(8 << 30),
        display_width: None,
        display_height: None,
        logical_cores: 8,
    }
}

#[test]
fn startup_and_report_stamp_each_adapter_with_its_own_driver() {
    let temp = tempfile::tempdir().unwrap();
    let mut hw = hardware_fixture();
    hw.arch = "ampere".into();
    hw.driver = Some("572.42".into());
    hw.driver_version = Some("32.0.15.7242 (NVIDIA 572.42)".into());
    hw.additional_adapters.push(hardware::AdditionalAdapter {
        gpu: "AMD Radeon RX 6750 XT".into(),
        vram_bytes: 12 << 30,
        driver_version: Some("32.0.21001.9024".into()),
    });
    assert_eq!(
        startup_gpu_lines(&hw),
        [
            "GPU: Test GPU | Arch: ampere | VRAM (MiB): 8192 | Driver: 32.0.15.7242 (NVIDIA 572.42)",
            "Additional GPU: AMD Radeon RX 6750 XT | Arch: rdna2 | VRAM (MiB): 12288 | Driver: 32.0.21001.9024",
        ]
    );
    let build = |hw: &hardware::Hardware| {
        report(&Config::default(), temp.path(), &History::default(), 0, hw)
    };
    let text = build(&hw);
    assert!(text.contains("Driver: 32.0.15.7242 (NVIDIA 572.42)\nAdditional GPU: AMD Radeon"));
    assert!(text.contains("Arch: rdna2\nVRAM (MiB): 12288\nDriver: 32.0.21001.9024"));
    hw.driver_version = None;
    assert!(build(&hw).contains("Driver: 572.42\n"));
    hw.driver = None;
    assert!(startup_gpu_lines(&hw)[0].ends_with("Driver: unknown"));
    assert!(build(&hw).contains("Driver: unknown\n"));
    hw.driver_version = Some("32.0.15.7 (NVIDIA 500.07)".into());
    hw.gpu = Some("Test GPU\nInjected".into());
    assert!(!startup_gpu_lines(&hw)[0].contains('\n'));
    assert!(build(&hw).contains("Driver: 32.0.15.7 (NVIDIA 500.07)"));
}

#[test]
fn fit_stamp_uses_saved_features_and_is_quiet_with_headroom() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = Config::default();
    config.paths.data_dir = temp.path().join("data");
    fs::create_dir_all(settings::path(&config.paths.data_dir).parent().unwrap()).unwrap();
    fs::write(
        settings::path(&config.paths.data_dir),
        "ray_reconstruction = on\nframe_generation = 2x\n",
    )
    .unwrap();
    #[cfg(target_os = "linux")]
    config.linux.pins.clear();
    let mut hw = hardware_fixture();
    hw.arch = "ampere".into();
    hw.vendor_id = Some(0x10de);
    config.launch.dlss_preset = "M".into();
    let build = |config: &Config, hw: &hardware::Hardware| {
        report(config, temp.path(), &History::default(), 0, hw)
    };
    hw.display_width = Some(2560);
    hw.display_height = Some(1440);
    config.launch.card_budget = Some(6900);
    let tight = build(&config, &hw);
    assert!(tight.contains("Config fit: tight"), "{tight}");
    assert!(tight.contains("upscaler_mode=default"));
    assert!(!tight.contains("dlss_preset=M"));
    config.launch.console = "series-x".into();
    hw.display_width = None;
    hw.display_height = None;
    config.launch.card_budget = None;
    let over = build(&config, &hw);
    let stamp = over
        .lines()
        .find(|line| line.starts_with("Config fit: over"))
        .unwrap();
    assert!(stamp.contains("7.0 GB usable on 8.0 GB ampere"));
    assert!(stamp.contains("ray_reconstruction, frame_generation=2x"));
    assert!(stamp.contains("resolution=default"));
    assert!(!stamp.contains("dlss_preset=M"));
    let json = over
        .lines()
        .find_map(|line| line.strip_prefix("Current launch settings: "))
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(json).unwrap();
    assert_eq!(parsed["configFit"]["verdict"], "over");
    hw.vram_bytes = Some(16 << 30);
    let fits = build(&config, &hw);
    assert!(!fits.contains("Config fit:"));
    assert!(fits.contains("\"verdict\":\"fits\""));

    fs::write(settings::path(&config.paths.data_dir), "").unwrap();
    assert!(build(&config, &hw).contains("dlss_preset=M"));
    config.launch.dlss_int8 = "m-perf".into();
    assert!(build(&config, &hw).contains("dlss_int8=m-perf"));
    for missing in [None, Some(0)] {
        hw.vram_bytes = missing;
        let unknown = build(&config, &hw);
        assert!(!unknown.contains("Config fit:"));
        assert!(unknown.contains("\"verdict\":\"fits\""));
    }
}

#[test]
fn log_payload_preserves_stream_and_adds_filter_fields() {
    for (source, kind, text, failed, category, level) in [
        (
            "stderr",
            Kind::Play,
            "2026-01-01T01:02:03Z  INFO vodka: ready",
            false,
            "game",
            "info",
        ),
        (
            "stderr",
            Kind::Play,
            "2026-01-01T01:02:03Z  WARN larp_gpu::shader_cache: missing",
            false,
            "shaders",
            "warn",
        ),
        (
            "stdout",
            Kind::Play,
            "PROGRESS 1/2",
            false,
            "shaders",
            "info",
        ),
        (
            "stderr",
            Kind::Play,
            "larp: unhandled exception 0xc0000005",
            false,
            "game",
            "error",
        ),
        (
            "stderr",
            Kind::Play,
            "Error: malformed image",
            false,
            "game",
            "error",
        ),
        (
            "launcher",
            Kind::Shaders,
            "Warning: found foreign shaders",
            false,
            "launcher",
            "warn",
        ),
        (
            "stderr",
            Kind::Shaders,
            "ERROR shader",
            false,
            "shaders",
            "error",
        ),
        (
            "launcher",
            Kind::Play,
            "Play ended with exit code 1",
            true,
            "launcher",
            "error",
        ),
        ("stdout", Kind::Profile, "done", false, "launcher", "info"),
    ] {
        let line = Line {
            source,
            text: text.into(),
        };
        assert_eq!(
            serde_json::to_value(LogEvent::new(&line, kind, failed)).unwrap(),
            serde_json::json!({ "source": source, "text": text, "level": level, "category": category })
        );
    }
}

#[test]
fn safe_issue_form_is_allowlisted_and_contains_no_report_data() {
    assert!(crate::COMMUNITY_LINKS.contains(&("report-issue", ISSUE_URL)));
    let url = reqwest::Url::parse(ISSUE_URL).unwrap();
    assert_eq!(url.scheme(), "https");
    assert_eq!(url.host_str(), Some("github.com"));
    assert_eq!(url.path(), "/skuza-oss/vodka/issues/new");
    let fields: std::collections::HashMap<_, _> = url.query_pairs().collect();
    assert_eq!(fields.len(), 4);
    assert_eq!(fields["template"], "bug_report.yml");
    assert!(!fields["title"].is_empty());
    assert!(fields["what"].contains("diagnostics"));
    assert!(fields["logs"].contains("paste"));
    assert!(ISSUE_URL.len() < 400);
}

#[test]
fn report_uses_validated_settings_and_verified_release_stamp_without_running_it() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path();
    let mut config = Config::default();
    let paths = &mut config.paths;
    paths.data_dir = base.join("data");
    paths.cache_dir = base.join("cache");
    paths.game_dir = base.join("game");
    paths.larp_exe = base.join("vodka.exe");
    config.launch.mfg_unlocker = base.join("private-dll-name.dll");
    let settings = settings::path(&paths.data_dir);
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        "upscaler_mode = native\nnickname = private-data\n",
    )
    .unwrap();
    let exe = b"MZ...VODKA-BUILD-ID:123456789abc-20261212000000;";
    fs::write(&paths.larp_exe, exe).unwrap();
    let mut history = History::default();
    for (source, kind, path) in [
        ("launcher", Kind::Play, &paths.game_dir),
        ("stderr", Kind::Play, &paths.data_dir),
        ("stdout", Kind::Shaders, &paths.cache_dir),
    ] {
        let line = Line {
            source,
            text: format!("dir={}", path.display()),
        };
        history.record(0, &[LogEvent::new(&line, kind, false)], None);
    }
    let text = report(&config, base, &history, 1, &hardware_fixture());
    for required in [
        "Launcher ",
        "Runtime ",
        "123456789abc-20261212000000",
        "Test OS",
        "Test GPU",
        "UMD 32.0.15.7216",
        "8192",
        "series-s",
        "upscaler_mode",
        "native",
        "missing",
        "<GAME>",
        "<DATA>",
        "<CACHE>",
    ] {
        assert!(text.contains(required), "missing {required} in {text}");
    }
    assert!(!text.contains("private"));
    assert!(!text.contains(&base.file_name().unwrap().to_string_lossy().to_string()));
    assert_eq!(fs::read(&config.paths.larp_exe).unwrap(), exe);
    assert!(!config.paths.cache_dir.exists());
    assert!(!config.paths.game_dir.exists());
    assert_eq!(runtime_version(Some("id"), "id", "1.2.3"), "1.2.3");
    assert_eq!(runtime_version(Some("id"), "other", "1.2.3"), UNKNOWN);
    assert_eq!(runtime_version(Some("dev"), "dev", "1.2.3"), UNKNOWN);
}

#[test]
fn malformed_or_missing_inputs_produce_no_raw_errors_or_untrusted_settings() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = Config::default();
    config.launch.resolution = "secret".to_owned();
    config.paths.larp_exe = temp.path().join("secret.exe");
    for bytes in [&b"malformed"[..], b"MZ...VODKA-BUILD-ID:123456789abc-20261212000000;VODKA-BUILD-ID:123456789abc-20261212000001;"] {
        fs::write(&config.paths.larp_exe, bytes).unwrap();
        assert_eq!(updater::installed_build_id(&config.paths.larp_exe), None);
    }
    config.paths.larp_exe = temp.path().join("secret-missing.exe");
    let text = report(
        &config,
        temp.path(),
        &History::default(),
        100,
        &hardware_fixture(),
    );
    assert!(text.contains("Runtime unknown (build unknown)"));
    assert!(text.contains("Runtime verification:\nunavailable"));
    assert!(text.contains("Current launch settings: unavailable"));
    assert!(!text.contains("secret"));
}

#[test]
fn copied_report_masks_network_addresses_without_rewriting_history() {
    let temp = tempfile::tempdir().unwrap();
    let mut history = History::default();
    let line = Line {
        source: "stderr",
        text: "connect [2001:db8::7]:443 via ::ffff:192.0.2.8 failed".into(),
    };
    history.record(0, &[LogEvent::new(&line, Kind::Play, false)], None);
    let original = history.lines.clone();
    let text = report(
        &Config::default(),
        temp.path(),
        &history,
        1,
        &hardware_fixture(),
    );
    assert!(text.contains("connect [<ADDRESS>]:443 via <ADDRESS> failed"));
    assert!(!text.contains("2001:db8") && !text.contains("192.0.2.8"));
    assert_eq!(history.lines, original);
}

#[test]
fn source_tails_are_bounded_independent_and_chronological() {
    let temp = tempfile::tempdir().unwrap();
    let mut history = History::default();
    for (source, kind) in [
        ("launcher", Kind::Play),
        ("stdout", Kind::Play),
        ("stderr", Kind::Shaders),
    ] {
        for i in 0..=MAX_LINES {
            let line = Line {
                source,
                text: format!("line-{i} {}", "🦀".repeat(900)),
            };
            history.record(0, &[LogEvent::new(&line, kind, false)], None);
        }
    }
    assert!(history.lines.iter().all(|q| q.len() == MAX_LINES));
    let build = |n| {
        report(
            &Config::default(),
            temp.path(),
            &history,
            n,
            &hardware_fixture(),
        )
    };
    let report = build(2);
    assert_eq!(report.matches("line-100 ").count(), 3);
    assert_eq!(report.matches("line-99 ").count(), 3);
    assert!(!report.contains("line-98 "));
    assert!(report.find("line-99 ") < report.find("line-100 "));
    assert!(!build(0).contains("line-"));
    let full = build(usize::MAX);
    assert!(full.len() <= REPORT_BYTES);
    assert_eq!(full.matches("line-100 ").count(), 3);
    let huge = Line {
        source: "stdout",
        text: "private".repeat(MAX_LINE_BYTES),
    };
    history.record(0, &[LogEvent::new(&huge, Kind::Play, false)], None);
    assert!(
        history.lines[Category::Game as usize]
            .back()
            .unwrap()
            .1
            .contains("omitted")
    );
}

fn play_line(history: &mut History, source: &'static str, text: &str, crash: Option<&Crash>) {
    let line = Line {
        source,
        text: text.into(),
    };
    history.record(
        history.attempts,
        &[LogEvent::new(&line, Kind::Play, false)],
        crash,
    );
}

fn overrides(upscaler: &str) -> settings::Values {
    settings::Values::from([("upscaler".to_owned(), upscaler.to_owned())])
}

fn section<'a>(text: &'a str, name: &str) -> &'a str {
    let start = text.find(&format!("\n{name} (current session)\n")).unwrap();
    let rest = &text[start + 1..];
    let body = &rest[rest.find('\n').unwrap() + 1..];
    body.find("\n\n").map_or(body, |end| &body[..end + 1])
}

#[test]
fn a_report_keeps_the_failed_attempt_and_its_choices_apart_from_later_ones() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path();
    let mut config = Config::default();
    config.paths.data_dir = base.join("data");
    config.paths.larp_exe = base.join("vodka.exe");
    config.launch.mfg_unlocker = base.join("private-dll-name.dll");
    let mut history = History::default();

    // A crashes as a Series X with DLSS.
    let a = history.begin(Kind::Play);
    let mut launch = config.launch.clone();
    launch.console = "series-x".into();
    history.snapshot(a, &launch, Some(&overrides("dlss")));
    play_line(
        &mut history,
        "launcher",
        &format!("Play • {}", config.paths.larp_exe.display()),
        None,
    );
    play_line(
        &mut history,
        "stderr",
        "larp: unhandled exception 0xc0000005 at nvwgf2umx.dll+0x1",
        None,
    );
    let crash = crate::process::crash::for_exit(0xc000_0005);
    play_line(
        &mut history,
        "launcher",
        "The game closed unexpectedly",
        Some(&crash),
    );
    history.end(
        a,
        Outcome::Failed("The game closed unexpectedly (0xC0000005)".into()),
    );

    // B is stopped from the launcher as a Series S with TAA, mouse adjusted.
    let b = history.begin(Kind::Play);
    history.snapshot(b, &config.launch, Some(&overrides("taa")));
    history.adjusted(b, "LARP_MOUSE_RAW_THREAD=0 (TrueKeys)");
    play_line(&mut history, "stderr", "frame 120 ok", None);
    history.end(b, Outcome::Stopped);

    // The folders change before the copy. The launch choices are B's.
    config.paths.data_dir = base.join("other-data");
    config.paths.larp_exe = base.join("moved").join("vodka.exe");
    let text = report(&config, base, &history, 100, &hardware_fixture());

    let latest = text.find("Latest attempt: #2 Play, started ").unwrap();
    let failed = text.find("Last failed attempt: #1 Play, started ").unwrap();
    assert!(latest < failed, "{text}");
    let (b_part, a_part) = text[latest..].split_at(failed - latest);
    assert!(
        b_part
            .lines()
            .next()
            .unwrap()
            .ends_with(", stopped from the launcher")
    );
    assert!(b_part.contains("  Launch settings: same as current\n"));
    assert!(b_part.contains(r#"  Game overrides: as current except upscaler="taa""#));
    assert!(b_part.contains("  Adjusted for this launch: LARP_MOUSE_RAW_THREAD=0 (TrueKeys)\n"));
    let a_head = a_part.lines().next().unwrap();
    assert!(
        a_head.ends_with(", failed: The game closed unexpectedly (0xC0000005)"),
        "{a_head}"
    );
    assert!(a_part.contains("  Launch settings: as current except console=\"series-x\"\n"));
    assert!(a_part.contains(r#"  Game overrides: as current except upscaler="dlss""#));
    assert!(!a_part.contains("Adjusted for this launch"));
    assert!(text.contains("Attempts (current session): 2\n"));
    assert!(text.contains("Last Play failure (current session, attempt #1): {"));

    let game = section(&text, "Game");
    assert_eq!(
        game,
        "-- attempt #1 --\n[stderr] larp: unhandled exception 0xc0000005 at nvwgf2umx.dll+0x1\n\
         -- attempt #2 --\n[stderr] frame 120 ok\n"
    );
    assert!(section(&text, "Launcher").starts_with("-- attempt #1 --\n[launcher] Play • "));
    assert!(!text.contains("private"));
    assert!(!text.contains(&base.file_name().unwrap().to_string_lossy().to_string()));
}

#[test]
fn an_attempt_that_never_started_shows_its_redacted_error_and_no_choices() {
    let temp = tempfile::tempdir().unwrap();
    let mut history = History::default();
    let n = history.begin(Kind::Play);
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap();
    history.end(
        n,
        Outcome::Failed(format!(
            "Saving settings: {home}/private/settings.ini: denied"
        )),
    );
    let text = report(
        &Config::default(),
        temp.path(),
        &history,
        100,
        &hardware_fixture(),
    );
    assert!(text.contains("Latest attempt: #1 Play, started "));
    assert!(text.contains(", ran 0 s, failed: Saving settings: "));
    assert!(text.contains("  Launch settings: unavailable\n  Game overrides: unavailable\n"));
    assert_eq!(
        text.matches("#1 Play").count(),
        1,
        "a failed latest attempt is shown once"
    );
    // As everywhere in the report, the home folder is replaced and the rest kept.
    assert!(text.contains(", failed: Saving settings: <HOME>/private/settings.ini: denied\n"));
    let user = std::path::Path::new(&home)
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    assert!(!text.contains(&home) && !text.contains(&user));
    assert!(text.contains("Last Play failure (current session): none"));
}

#[test]
fn lines_keep_the_attempt_given_and_a_failure_message_is_capped() {
    let temp = tempfile::tempdir().unwrap();
    let mut history = History::default();
    let first = history.begin(Kind::Play);
    let second = history.begin(Kind::Play);
    // A late line of the first attempt stays with it after the second began.
    let line = Line {
        source: "stderr",
        text: "late line of the first attempt".into(),
    };
    history.record(first, &[LogEvent::new(&line, Kind::Play, false)], None);
    history.end(
        second,
        Outcome::Failed("overlong failure ".repeat(SNAPSHOT_BYTES)),
    );
    let text = report(
        &Config::default(),
        temp.path(),
        &history,
        100,
        &hardware_fixture(),
    );
    assert!(text.contains("-- attempt #1 --\n[stderr] late line of the first attempt\n"));
    let failed = text
        .lines()
        .find(|l| l.starts_with("Latest attempt: #2 Play"))
        .unwrap();
    assert!(failed.ends_with(" [truncated]"));
    assert!(failed.len() < SNAPSHOT_BYTES + 200);
}

#[test]
fn attempt_markers_fit_the_source_budget_and_never_end_a_section() {
    let temp = tempfile::tempdir().unwrap();
    let mut history = History::default();
    for i in 0..=MAX_LINES {
        if i % 7 == 0 {
            history.begin(Kind::Play);
        }
        play_line(
            &mut history,
            "stdout",
            &format!("line-{i} {}", "x".repeat(300)),
            None,
        );
    }
    let text = report(
        &Config::default(),
        temp.path(),
        &history,
        usize::MAX,
        &hardware_fixture(),
    );
    assert!(text.len() <= REPORT_BYTES);
    let game = section(&text, "Game");
    assert!(game.len() <= SOURCE_BYTES, "{}", game.len());
    assert!(game.starts_with("-- attempt #"));
    assert!(game.ends_with(&format!("line-{MAX_LINES} {}\n", "x".repeat(300))));
    let numbers: Vec<u32> = game
        .lines()
        .filter_map(|l| {
            l.strip_prefix("-- attempt #")?
                .strip_suffix(" --")?
                .parse()
                .ok()
        })
        .collect();
    assert!(numbers.len() > 1 && numbers.windows(2).all(|w| w[0] + 1 == w[1]));
    assert_eq!(numbers.last(), Some(&history.attempts));
}

#[test]
fn durations_read_in_seconds_minutes_then_hours() {
    for (secs, text) in [
        (0, "0 s"),
        (59, "59 s"),
        (60, "1 min"),
        (3599, "59 min"),
        (3600, "1 h 00 min"),
        (7385, "2 h 03 min"),
    ] {
        assert_eq!(elapsed(Duration::from_secs(secs)), text);
    }
}

#[test]
fn a_shader_preparation_shows_its_launch_choices_but_no_game_overrides() {
    let temp = tempfile::tempdir().unwrap();
    let config = Config::default();
    let mut history = History::default();
    let n = history.begin(Kind::Shaders);
    history.snapshot(n, &config.launch, None);
    history.end(n, Outcome::Finished);
    let text = report(&config, temp.path(), &history, 100, &hardware_fixture());
    let block = &text[text
        .find("Latest attempt: #1 Prepare Shaders, started ")
        .unwrap()..];
    let block = &block[..block.find("\n\n").unwrap()];
    assert!(
        block.lines().next().unwrap().ends_with(", finished"),
        "{block}"
    );
    assert!(block.contains(
        "
  Launch settings: same as current"
    ));
    assert!(!block.contains("Game overrides"));
}

#[test]
fn a_snapshot_lists_only_what_differs_from_the_current_choices() {
    let then = r#"{"console":"series-x","rt":"hardware","upscaler":"dlss"}"#;
    assert_eq!(compare(then, Some(then)), "same as current");
    assert_eq!(compare(then, None), then);
    assert_eq!(compare("not json", Some(then)), "not json");
    assert_eq!(
        compare(
            then,
            Some(r#"{"console":"series-s","rt":"hardware","frame_rate":"60"}"#)
        ),
        r#"as current except console="series-x", upscaler="dlss", frame_rate not set"#
    );
}
