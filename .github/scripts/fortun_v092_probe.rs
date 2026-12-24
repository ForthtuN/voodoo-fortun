// Diagnostic-only compiler wrapper; never packages an executable.
use std::{env,fs,io::{self,Write},path::PathBuf,process::{Command,exit}};
fn main() {
 let mut a=env::args().skip(1); let compiler=a.next().expect("compiler");
 let mut args:Vec<String>=a.collect();
 let value=|k|args.windows(2).find(|p|p[0]==k).map(|p|p[1].as_str());
 let name=value("--crate-name").unwrap_or("query").to_owned();
 let runtime=value("--target")==Some("x86_64-pc-windows-msvc") && args.iter().any(|a|a.starts_with("--emit="));
 let base=PathBuf::from(env::var_os("RUNNER_TEMP").unwrap()).join("fortun-probe-logs");
 if runtime {
   let expected=fs::canonicalize(env::var("FORTUN_PROFILE").unwrap()).unwrap();
   let actual:Vec<_>=args.iter().enumerate().filter_map(|(i,a)|{
       let c=a.strip_prefix("-C").filter(|s|!s.is_empty()).or_else(||(i>0&&args[i-1]=="-C").then_some(a.as_str()))?;
       c.strip_prefix("profile-use=").map(|p|fs::canonicalize(p).unwrap())
   }).collect();
   assert_eq!(actual.as_slice(),&[expected],"profile-use");
   args.push("-Cllvm-args=-no-pgo-warn-mismatch=false".into());
   if name=="vodka" {
     for arg in &mut args {
       if let Some(emit)=arg.strip_prefix("--emit=") {
          *arg=format!("--emit={}",emit.split(',').filter(|e|*e!="link").collect::<Vec<_>>().join(","));
       }
     }
     args.retain(|a|a!="--emit=");
     assert!(args.iter().any(|a|a.contains("llvm-ir")));
   }
 }
 let out=Command::new(compiler).args(&args).output().expect("compiler");
 if runtime {
   assert!(name.bytes().all(|c|c.is_ascii_alphanumeric()||c==b'_'));
   fs::write(base.join(format!("{}-{}.log",name,std::process::id())),&out.stderr).unwrap();
   if out.status.success() && matches!(name.as_str(),"larp_gpu"|"vodka") {
      fs::write(base.join(format!("{name}.done")),b"checked\n").unwrap();
   }
 }
 io::stdout().write_all(&out.stdout).unwrap();io::stderr().write_all(&out.stderr).unwrap();
 exit(out.status.code().unwrap_or(1));
}
