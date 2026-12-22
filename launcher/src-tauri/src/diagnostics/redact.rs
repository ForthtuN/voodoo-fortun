//! Scrub complete lines before applying the report byte budget. Paths may be
//! native, escaped debug strings, file URIs or Windows extended-length names.
use crate::config::Paths;
use regex::{Regex, RegexBuilder};
use std::{borrow::Cow, net::Ipv6Addr, path::Path, sync::LazyLock};

static SEPARATORS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"/+").unwrap());
static EXTENDED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)/{2,}\?/+(?:unc/+)?").unwrap());
static OTHER_PATH: LazyLock<Regex> = LazyLock::new(|| {
    // A masked address inside a path must not expose the rest of it.
    Regex::new(r#"(?i)(?:[a-z]:/+|//+|(?:^|[\s=:(\["'])/(?:<ADDRESS>|[^/])|(?:^|[\s=:(\["'])~/)(?:<ADDRESS>|[^"<>\r\n])*"#)
        .unwrap()
});
// Also catch relative profile paths, and profiles below a configured drive root.
static PROFILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\b(?:users|home|documents and settings)/+(?:<ADDRESS>|[^/<>"\r\n])+"#)
        .unwrap()
});
static PRIVATE_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:wineprefix|wine|protonpath|pressure_vessel_filesystems_rw|xdg_[a-z_]+|larp_linux_data|larp_linux_cache|steam_compat_install_path|authorization|cookie|password|passwd|(?:access[_-]?)?token|secret|api[_-]?key|username|hostname|computername|machine[_-]?name|user|userprofile)\s*[:=]|(?:^|\s)host\s*[:=]|\bbearer\s+").unwrap()
});
static ADDRESS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[\w.+%-]+@[\w.-]+|\b(?:\d{1,3}\.){3}\d{1,3}\b").unwrap());

// Find candidates only. Let the standard library distinguish IPv6 from
// timestamps and other colon-separated diagnostics. Keep ports outside [].
static IPV6: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\b[0-9a-f]{1,4}:[0-9a-f]*:|::)[0-9a-f:]*(?:\.[0-9]{1,3}){0,3}(?:%[\w.-]+)?")
        .unwrap()
});

fn redact_ipv6(line: &str) -> Cow<'_, str> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    IPV6.replace_all(line, |caps: &regex::Captures<'_>| {
        let m = caps.get(0).unwrap();
        let token = &line[m.range()];
        let address = token.split('%').next().unwrap();
        let at_end = !line[m.end()..].starts_with(word);
        // A label followed by an address starting with :: (e.g. peer:::1).
        if token.starts_with(":::") && at_end && address[1..].parse::<Ipv6Addr>().is_ok() {
            return Cow::Borrowed(":<ADDRESS>");
        }
        // Keep Rust paths such as module::add and <T as Add>::add intact.
        let before = &line[..m.start()];
        if before.ends_with(word)
            || (token.starts_with("::") && before.ends_with('>') && !before.ends_with("->"))
        {
            return Cow::Borrowed(token);
        }
        if at_end && address.parse::<Ipv6Addr>().is_ok() {
            return Cow::Borrowed("<ADDRESS>");
        }
        // A message like ":failed" can contribute hex digits to the match.
        if let Some((ip, suffix)) = token.rsplit_once(':')
            && (suffix.is_empty() || !at_end)
            && ip.parse::<Ipv6Addr>().is_ok()
        {
            return Cow::Owned(format!("<ADDRESS>:{suffix}"));
        }
        Cow::Borrowed(token)
    })
}

fn normalize(text: &str) -> String {
    let text = text.replace('\\', "/");
    EXTENDED
        .replace_all(&text, |caps: &regex::Captures<'_>| {
            if caps[0].to_ascii_lowercase().contains("unc") {
                "//"
            } else {
                ""
            }
        })
        .into_owned()
}

pub(super) struct Redactor {
    roots: Vec<(Regex, &'static str)>,
    names: Vec<Regex>,
}

impl Redactor {
    pub(super) fn new(paths: &Paths, base: &Path) -> Self {
        let mut roots = vec![
            (paths.cache_dir.clone(), "<CACHE>"),
            (paths.data_dir.clone(), "<DATA>"),
            (paths.game_dir.clone(), "<GAME>"),
            (paths.shader_replace.clone(), "<SHADERS>"),
            (paths.mods_dir.clone(), "<MODS>"),
            (base.to_owned(), "<LAUNCHER>"),
        ];
        if let Some(parent) = paths.larp_exe.parent() {
            roots.push((parent.to_owned(), "<RUNTIME>"));
        }
        let mut names: Vec<_> = ["USERNAME", "USER", "COMPUTERNAME", "HOSTNAME", "USERDOMAIN"]
            .into_iter()
            .filter_map(|key| std::env::var(key).ok())
            .collect();
        #[cfg(target_os = "linux")]
        if let Ok(host) = std::fs::read_to_string("/proc/sys/kernel/hostname") {
            names.push(host.trim().to_owned());
        }
        for key in ["HOME", "USERPROFILE"] {
            if let Some(home) = std::env::var_os(key) {
                let home = Path::new(&home);
                if let Some(name) = home.file_name() {
                    names.push(name.to_string_lossy().into_owned());
                }
                roots.push((home.to_owned(), "<HOME>"));
            }
        }
        Self::from_parts(
            roots
                .iter()
                .map(|(path, token)| (path.to_string_lossy().into_owned(), *token)),
            names,
        )
    }

    fn from_parts(
        roots: impl IntoIterator<Item = (String, &'static str)>,
        names: Vec<String>,
    ) -> Self {
        let mut paths: Vec<_> = roots
            .into_iter()
            .filter(|(path, _)| !path.is_empty())
            .collect();
        paths.sort_by_key(|(path, _)| std::cmp::Reverse(path.len()));
        let roots = paths
            .into_iter()
            .filter_map(|(path, token)| {
                let path = normalize(&path);
                let path = path.trim_end_matches('/');
                if path.is_empty() || path.len() > 4096 {
                    return None;
                }
                let unc = path.starts_with("//");
                let path = SEPARATORS.replace_all(path, "/");
                let pattern = regex::escape(&path).replace('/', "/+");
                let prefix = if unc { "/" } else { "" };
                RegexBuilder::new(&format!(r#"{prefix}{pattern}(/+|[\s"'\\,;)\]]|$)"#))
                    .case_insensitive(true)
                    .build()
                    .ok()
                    .map(|re| (re, token))
            })
            .collect();
        let names = names
            .into_iter()
            .filter(|s| !s.is_empty() && s.len() <= 1024)
            .filter_map(|name| {
                let mut pattern = regex::escape(&name);
                if name.chars().count() <= 2 {
                    pattern = format!(r"\b{pattern}\b");
                }
                RegexBuilder::new(&pattern)
                    .case_insensitive(true)
                    .build()
                    .ok()
            })
            .collect();
        Self { roots, names }
    }

    pub(super) fn line(&self, text: &str) -> String {
        if PRIVATE_LINE.is_match(text) {
            return "<PRIVATE>".to_owned();
        }
        let mut line = normalize(text);
        for (root, token) in &self.roots {
            line = root
                .replace_all(&line, |caps: &regex::Captures<'_>| {
                    format!(
                        "{token}{}",
                        if caps[1].starts_with('/') {
                            "/"
                        } else {
                            &caps[1]
                        }
                    )
                })
                .into_owned();
        }
        // Handle IPv6 before a network prefix (::/64) looks like a path
        // or the dotted tail of a mapped address is redacted separately.
        line = OTHER_PATH
            .replace_all(&redact_ipv6(&line), "<PATH>")
            .into_owned();
        line = PROFILE.replace_all(&line, "<HOME>").into_owned();
        line = ADDRESS.replace_all(&line, "<ADDRESS>").into_owned();
        for name in &self.names {
            line = name.replace_all(&line, "<PRIVATE>").into_owned();
        }
        line.retain(|c| !c.is_control());
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scrubber() -> Redactor {
        Redactor::from_parts(
            [
                (r"C:\Users\Zoë 李".into(), "<HOME>"),
                (r"C:\Users\Zoë 李\My Game\".into(), "<GAME>"),
                (r"\\Office Server\shared files\data".into(), "<DATA>"),
                (r"C:\Users\Zoë 李\My Game\cache".into(), "<CACHE>"),
                ("/home/Лена/игры".into(), "<GAME>"),
                ("".into(), "<IGNORED>"),
            ],
            vec!["Zoë 李".into(), "DEV-PC".into(), "Лена".into()],
        )
    }

    #[test]
    fn longest_match_mixed_case_verbatim_unc_and_unicode() {
        let s = scrubber();
        for (input, expected) in [
            (r"C:\Users\Zoë 李\My Game\foo.bin", "<GAME>/foo.bin"),
            (r"\\?\C:\Users\Zoë 李\My Game\cache\test", "<CACHE>/test"),
            ("c:/users/ZOË 李/my game/cache/test", "<CACHE>/test"),
            (r"C:\\Users\\Zoë 李\\My Game\\cache\\file", "<CACHE>/file"),
            (r"\\?\UNC\Office Server\shared files\data\log", "<DATA>/log"),
            ("//Office Server/shared files/data/save", "<DATA>/save"),
            (r"\\Office Server\shared files\data\save", "<DATA>/save"),
            ("/home/ЛЕНА/игры/test", "<GAME>/test"),
            (r"C:\Users\Zoë 李\Documents", "<HOME>/Documents"),
        ] {
            assert_eq!(s.line(input), expected, "{input}");
        }
    }

    #[test]
    fn redact_ipv6_addresses_without_hiding_diagnostic_context() {
        let s = scrubber();
        for (input, expected) in [
            ("peer=2001:db8::42", "peer=<ADDRESS>"),
            ("peer=2001:db8::42: timeout", "peer=<ADDRESS>: timeout"),
            ("peer=2001:db8::1:timeout", "peer=<ADDRESS>:timeout"),
            ("peer=2001:db8::1:failed", "peer=<ADDRESS>:failed"),
            ("src->2001:db8::1->::1", "src-><ADDRESS>-><ADDRESS>"),
            ("peer:::1", "peer:<ADDRESS>"),
            ("route=2001:db8::/64", "route=<ADDRESS>/64"),
            (
                "src=[::1]:4040 dst=[fe80::a%25en0]:8080",
                "src=[<ADDRESS>]:4040 dst=[<ADDRESS>]:8080",
            ),
            ("remote:2001:db8::1", "remote:<ADDRESS>"),
            (
                "[2001:0DB8:0000:0001:0002:0003:0004:0005]:443",
                "[<ADDRESS>]:443",
            ),
            ("local [fe80::a:b%12]:4040", "local [<ADDRESS>]:4040"),
            ("device=fe80::aa%enp0s3", "device=<ADDRESS>"),
            ("mapped ::ffff:192.0.2.16", "mapped <ADDRESS>"),
            (
                "peer 2001:db8::, next ::1.",
                "peer <ADDRESS>, next <ADDRESS>.",
            ),
        ] {
            assert_eq!(s.line(input), expected, "{input}");
        }
    }

    #[test]
    fn preserve_module_paths_timestamps_and_other_colon_separated_values() {
        let s = scrubber();
        for line in [
            "12:34:56.789 ERROR larp_gpu::host: device lost 0x887A0005",
            "larp_gpu::cache::add failed in foo::dead_code",
            "frame <T as core::ops::Add>::add in Foo<T>::{closure#0}",
            "WARN adapter 10:20:30:40:50:60",
            "larp_gpu::d3d12::device::create: step 1",
            "info std::thread::Builder video::decoder::ffmpeg",
            "0xC0000005 amdxc64.dll+0x1234",
        ] {
            assert_eq!(s.line(line), line);
        }
    }

    #[test]
    fn remove_unknown_roots_names_network_addresses_and_secrets() {
        let s = scrubber();
        for input in [
            "/tmp/2001:db8::1/A Private Name/log",
            "file=/2001:db8::1/A Private Name/log",
            "relative=Users/2001:db8::1-private name/settings",
            r"reading \\other-pc\secret\A Private Name\save",
            r"dir=\\?\UNC\other-pc\secret\A Private Name\save",
            r"file=C:\Users\A Private Name\file",
            r"relative=Users\A Private Name\AppData\Local",
            r"dir=C:\Users\Zoë 李\My Game\Users\A Private Name\Documents",
            r"/home/A Private Name/documents",
            r"file:///C:/Users/A%20Private%20Name/settings.ini",
            "user=secret",
            "Authorization: Bearer secret",
            "access_token=secret",
            "USERPROFILE=secret",
            "WINEPREFIX=secret",
            "PROTONPATH=secret",
            "WINE=secret",
            "PRESSURE_VESSEL_FILESYSTEMS_RW=/mnt/secret:/run/media/private name",
            "XDG_CONFIG_HOME=secret",
            "LARP_LINUX_DATA=secret",
            r"guest=Z:\run\media\A Private Name\prefix",
            "secret@example.com 192.168.0.1",
            "DEV-pc\\Zoë 李",
            "Лена@dev-pc",
        ] {
            let output = s.line(input).to_lowercase();
            for needle in [
                "secret",
                "192.168",
                "dev-pc",
                "private name",
                "private%20name",
                "other-pc",
                "zoë",
                "лена",
            ] {
                assert!(!output.contains(needle), "{input} => {output}");
            }
        }
        assert_eq!(
            s.line("WARN 0xC0000005 amdxc64.dll+0x1234"),
            "WARN 0xC0000005 amdxc64.dll+0x1234"
        );
        assert_eq!(
            s.line("ERROR larp_gpu::host: device lost"),
            "ERROR larp_gpu::host: device lost"
        );
    }
}
