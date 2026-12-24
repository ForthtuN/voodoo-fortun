use std::{env,fs,process::{Command,exit}};
fn main() {
    let mut argv = env::args().skip(1);
    let compiler = argv.next().expect("compiler");
    let args: Vec<String> = argv.collect();
    assert!(!args.iter().any(|a| a.contains("profile-use") || a.contains("profile-generate") || a.contains("instrument-coverage")), "PGO or instrumentation not allowed");
    let value = |key: &str| args.windows(2).find(|p| p[0]==key).map(|p| p[1].as_str());
    let name=value("--crate-name").unwrap_or("");
    let runtime=value("--target")==Some("x86_64-pc-windows-msvc") && args.iter().any(|a| a.starts_with("--emit=") && a.split(['=',',']).any(|x|x=="link"));
    let status=Command::new(compiler).args(&args).status().expect("compiler invocation");
    if status.success() && runtime && matches!(name,"larp_gpu"|"vodka") {
        assert!(args.iter().any(|a| a.contains("target-cpu=x86-64-v3")),"runtime target CPU");
        fs::write(std::path::PathBuf::from(env::var_os("RUNNER_TEMP").unwrap()).join(format!("fortun-no-pgo-{name}")),b"checked\n").unwrap();
    }
    exit(status.code().unwrap_or(1));
}
