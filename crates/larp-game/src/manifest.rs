//! Package lookup shared with the native launcher on case-sensitive filesystems.
use std::fs;
use std::path::{Path, PathBuf};

pub fn find_title_manifest(title_dir: &Path) -> Option<PathBuf> {
    const CONFIG: &str = "MicrosoftGame.config";
    const TEXT: &str = "MicrosoftGame.Config.txt";
    let primary = title_dir.join(CONFIG);
    if primary.is_file() {
        return Some(primary);
    }
    // A mixed-case config must also win over an exact .txt match.
    let text = title_dir.join(TEXT);
    let mut fallback = text.is_file().then_some(text);
    if let Ok(entries) = fs::read_dir(title_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.eq_ignore_ascii_case(CONFIG) && entry.path().is_file() {
                return Some(entry.path());
            }
            if fallback.is_none() && name.eq_ignore_ascii_case(TEXT) && entry.path().is_file() {
                fallback = Some(entry.path());
            }
        }
    }
    fallback
}
