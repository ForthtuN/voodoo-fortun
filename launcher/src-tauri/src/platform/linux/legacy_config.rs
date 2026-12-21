use super::{Environment, Install, Runner, initial};
use crate::config::Config;
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn parse_legacy_settings(bytes: &[u8], mut config: Config) -> Result<Config> {
    let json: serde_json::Value = serde_json::from_slice(bytes)?;
    let obj = json.as_object().context("Expected a settings object")?;
    let read = |key: &str| -> Result<Option<&str>> {
        obj.get(key)
            .map(|v| {
                v.as_str()
                    .filter(|s| !s.contains(['\0', '\n', '\r']))
                    .with_context(|| format!("Invalid setting for {key}"))
            })
            .transpose()
    };
    let choice = |key: &str, allowed: &[&str]| -> Result<Option<String>> {
        let Some(s) = read(key)? else { return Ok(None) };
        ensure!(allowed.contains(&s), "Invalid setting for {key}");
        Ok(Some(s.to_lowercase()))
    };
    if let Some(r) = choice("runner", &["Proton", "Wine"])? {
        config.linux.runner = if r == "wine" {
            Runner::Wine
        } else {
            Runner::Proton
        };
    }
    if let Some(c) = choice("console", &["Series S", "Series X"])? {
        config.launch.console = c.replace(' ', "-");
    }
    if let Some(m) = choice("mode", &["Full", "Balanced", "Fast"])? {
        config.launch.prepare_mode = m;
    }
    if let Some(r) = read("resolution")? {
        ensure!(
            r == "Inherit"
                || crate::settings::SETTINGS
                    .iter()
                    .any(|d| d.key == "resolution" && d.choices.iter().any(|v| v.text == r)),
            "Invalid setting for resolution"
        );
        if r != "Inherit" {
            config.launch.resolution = r.into();
        }
    }
    for (key, allowed) in [
        ("frame_rate", &["Inherit", "20", "30", "40", "60"][..]),
        ("display_mode", &["Inherit", "Borderless", "Windowed"]),
        ("upscaler", &["Inherit", "Off", "FSR", "DLSS", "XeSS"]),
        (
            "upscaler_scale",
            &[
                "Inherit",
                "Native",
                "Ultra quality",
                "Quality",
                "Balanced",
                "Performance",
                "Ultra performance",
            ],
        ),
        ("frame_generation", &["Off", "Inherit", "2x", "3x", "4x"]),
    ] {
        if let Some(v) = choice(key, allowed)? {
            let id = if key == "upscaler_scale" {
                "upscaler_mode"
            } else {
                key
            };
            if v == "inherit" {
                config.linux.pins.remove(id);
            } else {
                config.linux.pins.insert(id.into(), v);
            }
        }
    }
    let p = &mut config.paths;
    let o = &mut config.linux;
    for (key, target) in [
        ("game", &mut p.game_dir),
        ("data", &mut p.data_dir),
        ("cache", &mut p.cache_dir),
        ("wine", &mut o.wine),
        ("proton", &mut o.proton),
        ("fsr", &mut o.fsr),
        ("wine_prefix", &mut o.wine_prefix),
        ("proton_prefix", &mut o.proton_prefix),
    ] {
        if let Some(v) = read(key)? {
            *target = v.into();
        }
    }
    config.validate()?;
    Ok(config)
}

pub(crate) fn candidate(base: &Path) -> Result<Option<PathBuf>> {
    if let Some(saved) = Config::read_saved(base)? {
        saved
            .validate()
            .with_context(|| format!("Repair {}", base.join("launcher-config.json").display()))?;
        return Ok(None);
    }
    let dir = Environment::capture().xdg("XDG_CONFIG_HOME", ".config")?;
    for path in [
        dir.join("vodka/launcher.json"),
        dir.join("app.skuza.vodka/launcher-config.json"),
    ] {
        if path.try_exists()? {
            return Ok(Some(path));
        }
    }
    Ok(None)
}
pub(crate) fn prior(base: &Path) -> Result<Option<Config>> {
    let Some(path) = candidate(base)? else {
        return Ok(None);
    };
    let load = || -> Result<Config> {
        let bytes = fs::read(&path)?;
        let mut c = if path.ends_with("launcher.json") {
            let mut defaults = initial(base);
            // Start with blank paths so populate can distinguish inherited
            // values from explicit saved paths, even when the paths coincide.
            defaults.paths = Default::default();
            defaults.linux.game_file.clear();
            parse_legacy_settings(&bytes, defaults)?
        } else {
            let mut c: Config = serde_json::from_slice(&bytes)?;
            c.migrate_rain_fix();
            c.validate()?;
            c
        };
        let env = Environment::capture();
        if let Ok(i) = Install::resolve(&env, &c.paths.shader_replace) {
            if c.paths.larp_exe.exists() {
                i.validate(&c.paths.larp_exe)?;
            }
            c.paths.larp_exe = i.core;
        }
        env.populate(&mut c)?;
        Ok(c)
    };
    load()
        .map(Some)
        .with_context(|| format!("Repair {} before importing settings", path.display()))
}
pub(crate) fn accept(base: &Path, import: bool) -> Result<Config> {
    ensure!(candidate(base)?.is_some(), "No pending settings import");
    let mut c = if import {
        prior(base)?.context("No settings to import")?
    } else {
        initial(base)
    };
    c.migrate_profiles();
    c.save(base)?;
    Ok(c)
}
pub(crate) fn ready(base: &Path) -> Result<()> {
    ensure!(
        candidate(base)?.is_none(),
        "Review the previous Linux launcher settings first"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schema_and_exact_scale() {
        let c = parse_legacy_settings(
            br#"{"upscaler_scale":"Quality","frame_generation":"Inherit","runner":"Wine",
                "console":"Series X","mode":"Balanced","fsr":"~/custom","future":true}"#,
            Config::default(),
        )
        .unwrap();
        assert_eq!(c.linux.runner, Runner::Wine);
        assert_eq!(c.launch.console, "series-x");
        assert_eq!(c.launch.prepare_mode, "balanced");
        assert_eq!(
            c.linux.overrides().unwrap(),
            [("LARP_UPSCALER_SCALE", "0.6666666666666666".into())]
        );
        assert_eq!(c.linux.fsr, Path::new("~/custom"));
        for bad in [
            r#"{"upscaler":"fsr"}"#,
            r#"{"game":1}"#,
            r#"{"resolution":"default"}"#,
            "null",
            "[",
        ] {
            assert!(parse_legacy_settings(bad.as_bytes(), Config::default()).is_err());
        }
    }

    #[test]
    fn maps_all_paths_and_rejects_control_characters() {
        let c = parse_legacy_settings(
            br#"{
                "game":"/games/title",
                "data":"/data/vodka",
                "cache":"/cache/vodka",
                "wine":"/usr/bin/wine",
                "proton":"/opt/ge-proton",
                "fsr":"/opt/fsr",
                "wine_prefix":"/pfx/wine",
                "proton_prefix":"/pfx/proton",
                "resolution":"1920x1080",
                "frame_rate":"60",
                "display_mode":"Borderless",
                "upscaler":"DLSS"
            }"#,
            Config::default(),
        )
        .unwrap();
        assert_eq!(c.paths.game_dir, Path::new("/games/title"));
        assert_eq!(c.paths.data_dir, Path::new("/data/vodka"));
        assert_eq!(c.paths.cache_dir, Path::new("/cache/vodka"));
        assert_eq!(c.linux.wine, Path::new("/usr/bin/wine"));
        assert_eq!(c.linux.proton, Path::new("/opt/ge-proton"));
        assert_eq!(c.linux.fsr, Path::new("/opt/fsr"));
        assert_eq!(c.linux.wine_prefix, Path::new("/pfx/wine"));
        assert_eq!(c.linux.proton_prefix, Path::new("/pfx/proton"));
        assert_eq!(c.launch.resolution, "1920x1080");
        assert_eq!(
            c.linux.pins.get("frame_rate").map(String::as_str),
            Some("60")
        );
        assert_eq!(
            c.linux.pins.get("display_mode").map(String::as_str),
            Some("borderless")
        );
        assert_eq!(
            c.linux.pins.get("upscaler").map(String::as_str),
            Some("dlss")
        );

        for key in [
            "game",
            "data",
            "cache",
            "wine",
            "proton",
            "fsr",
            "wine_prefix",
            "proton_prefix",
        ] {
            for bad_char in [r"\n", r"\r", r"\u0000"] {
                let payload = format!(r#"{{"{key}":"/path/{bad_char}bad"}}"#);
                let err = parse_legacy_settings(payload.as_bytes(), Config::default())
                    .unwrap_err()
                    .to_string();
                assert!(err.contains(&format!("Invalid setting for {key}")), "{err}");
            }
        }
    }

    #[test]
    fn inherit_resolution_preserves_default_and_candidate_skips_valid_saved_config() {
        let mut initial_cfg = Config::default();
        initial_cfg.launch.resolution = "2560x1440".into();
        let c = parse_legacy_settings(br#"{"resolution":"Inherit"}"#, initial_cfg).unwrap();
        assert_eq!(c.launch.resolution, "2560x1440");

        let tmp = tempfile::tempdir().unwrap();
        Config::default().save(tmp.path()).unwrap();
        assert_eq!(candidate(tmp.path()).unwrap(), None);

        let mut invalid = Config::default();
        invalid.launch.console = "invalid-console".into();
        fs::write(
            tmp.path().join("launcher-config.json"),
            serde_json::to_vec(&invalid).unwrap(),
        )
        .unwrap();
        let err = candidate(tmp.path()).unwrap_err().to_string();
        assert!(err.contains("Repair"), "{err}");
    }
}
