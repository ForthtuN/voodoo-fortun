// Runtime-only PGO witness. Capture pre-link larp_gpu IR, not the final LTO module.
use std::{env,fs,io::{self,Write},path::PathBuf,process::{Command,exit}};
fn main() {
 let mut a=env::args().skip(1); let compiler=a.next().expect("compiler");
 let mut args:Vec<String>=a.collect();
 let value=|k|args.windows(2).find(|p|p[0]==k).map(|p|p[1].as_str());
 let name=value("--crate-name").unwrap_or("query").to_owned();
 let target=value("--target")==Some("x86_64-pc-windows-msvc");
 let link=args.iter().any(|a|a.starts_with("--emit=")&&a.split(['=',',']).any(|x|x=="link"));
 let profile_args:Vec<_>=args.iter().enumerate().filter_map(|(i,a)|{
   let c=a.strip_prefix("-C").filter(|s|!s.is_empty()).or_else(||(i>0&&args[i-1]=="-C").then_some(a.as_str()))?;
   c.strip_prefix("profile-use=").map(str::to_owned)
 }).collect();
 let required=target&&link&&matches!(name.as_str(),"larp_gpu"|"vodka");
 let runtime=target&&link&&(!profile_args.is_empty()||required);
 let base=PathBuf::from(env::var_os("RUNNER_TEMP").unwrap());
 if runtime {
   let expected=fs::canonicalize(env::var("FORTUN_PROFILE").unwrap()).unwrap();
   let actual:Vec<_>=profile_args.iter().map(|p|fs::canonicalize(p).unwrap()).collect();
   assert_eq!(actual.as_slice(),&[expected],"profile-use");
   args.push("-Cllvm-args=-no-pgo-warn-mismatch=false".into());
   if name=="larp_gpu" {
      let side=base.join("fortun-gpu-prelink.ll");
      let emit=args.iter_mut().find(|a|a.starts_with("--emit=")).unwrap();
      emit.push_str(&format!(",llvm-ir={}",side.display()));
   }
 }
 let out=Command::new(compiler).args(&args).output().expect("compiler");
 if runtime {
   assert!(name.bytes().all(|c|c.is_ascii_alphanumeric()||c==b'_'));
   fs::write(base.join("fortun-release-diagnostics").join(format!("{}-{}.log",name,std::process::id())),&out.stderr).unwrap();
   if out.status.success() && required {
      fs::write(base.join(format!("fortun-{name}-profile-use")),b"checked\n").unwrap();
   }
 }
 io::stdout().write_all(&out.stdout).unwrap();io::stderr().write_all(&out.stderr).unwrap();
 exit(out.status.code().unwrap_or(1));
}
