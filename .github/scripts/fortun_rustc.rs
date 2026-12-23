// CI-only Cargo RUSTC_WRAPPER. No shell, no second runtime build. Preserve all
// normal outputs; request a private IR sidecar from the actual fat-LTO link.
use std::{env, fs, path::{Path, PathBuf}, process::{Command, exit}};

fn main() {
    let mut args = env::args().skip(1);
    let compiler = args.next().expect("Cargo rustc");
    let mut args: Vec<String> = args.collect();
    let value = |key| args.windows(2).find(|p| p[0] == key).map(|p| p[1].as_str());
    let krate = value("--crate-name").unwrap_or("").to_owned();
    let runtime = matches!(krate.as_str(), "larp_gpu" | "vodka")
        && value("--target") == Some("x86_64-pc-windows-msvc")
        && args.iter().any(|a| a.starts_with("--emit=") && a.split(['=', ',']).any(|v| v == "link"));
    if runtime {
        let expected = fs::canonicalize(env::var("FORTUN_PROFILE").unwrap()).unwrap();
        let mut actual = vec![];
        for (i, a) in args.iter().enumerate() {
            let codegen = a.strip_prefix("-C").filter(|s| !s.is_empty())
                .or_else(|| (i > 0 && args[i-1] == "-C").then_some(a.as_str()));
            if let Some(p) = codegen.and_then(|c| c.strip_prefix("profile-use=")) {
                actual.push(fs::canonicalize(Path::new(p)).expect("profile-use path"));
            }
        }
        assert_eq!(actual.as_slice(), &[expected], "actual rustc profile-use argument");
        let private = PathBuf::from(env::var_os("RUNNER_TEMP").unwrap());
        if krate == "vodka" {
            let sidecar = private.join("fortun-linked-runtime.ll");
            let emit = args.iter_mut().find(|a| a.starts_with("--emit=")).unwrap();
            emit.push_str(&format!(",llvm-ir={}", sidecar.display()));
        }
        args.push("-Cllvm-args=-no-pgo-warn-mismatch=false".to_owned());
        fs::write(private.join(format!("fortun-{krate}-profile-use")), b"checked\n").unwrap();
    }
    let status = Command::new(compiler).args(args).status().expect("rustc invocation");
    exit(status.code().unwrap_or(1));
}
