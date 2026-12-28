use clcdh::config::Config;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("clcdh_cli_test_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_clcdh")
}

#[test]
fn help_exits_zero_with_matching_defaults_and_indentation() {
    let out = Command::new(bin()).arg("--help").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let d = Config::default();
    assert!(text.contains("  --size N"));
    assert!(text.contains(&format!("[default: {}]", d.ticks)));
    assert!(text.contains(&format!("derived {:.4}", d.rho_crit())));
    assert!(text.contains("--rho-crit"));
    assert!(text.contains("--r-coord"));
    assert!(!text.contains('\u{2014}'));
}

#[test]
fn invalid_arguments_exit_2_cleanly() {
    let cases: Vec<Vec<&str>> = vec![
        vec!["--c", "0"],
        vec!["--c", "-1"],
        vec!["--c", "nan"],
        vec!["--size", "4"],
        vec!["--size", "100000"],
        vec!["--rho-crit", "0"],
        vec!["--g-eff", "-2"],
        vec!["--diffusion", "0.5"],
        vec!["--hub-spacing", "100"],
        vec!["--size"],
        vec!["--size", "abc"],
        vec!["--front-fraction", "0.5"],
        vec!["--bogus"],
    ];
    for extra in cases {
        let mut args: Vec<&str> = extra.clone();
        args.push("--no-output");
        let out = Command::new(bin()).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "args {args:?} stderr: {}", String::from_utf8_lossy(&out.stderr));
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.starts_with("error:"), "expected clean error line, got {err}");
        assert!(!err.contains("panicked"), "panic leaked for {args:?}: {err}");
    }
}

#[test]
fn zero_ticks_valid_run_succeeds() {
    let out = Command::new(bin())
        .args(["--size", "32", "--ticks", "0", "--no-output"])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn broken_pipe_is_not_a_panic() {
    let mut child = Command::new(bin())
        .args(["--ticks", "120", "--no-output"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut first = String::new();
    reader.read_line(&mut first).unwrap();
    drop(reader);
    let status = child.wait().unwrap();
    assert!(status.success() || status.code() == Some(0));
}

#[test]
fn end_to_end_outputs_determinism_and_flag_effects() {
    let dir = TempDir::new();
    let run_once = |name: &str, extra: &[&str]| -> PathBuf {
        let sub = dir.0.join(name);
        fs::create_dir_all(&sub).unwrap();
        let png = sub.join("out.png");
        let csv = sub.join("t.csv");
        let hcsv = sub.join("h.csv");
        let rcsv = sub.join("r.csv");
        let mut args: Vec<String> = vec![
            "--size".into(),
            "48".into(),
            "--ticks".into(),
            "30".into(),
            "--out".into(),
            png.to_string_lossy().into_owned(),
            "--csv".into(),
            csv.to_string_lossy().into_owned(),
            "--hub-csv".into(),
            hcsv.to_string_lossy().into_owned(),
            "--radial-csv".into(),
            rcsv.to_string_lossy().into_owned(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        let out = Command::new(bin()).args(&args).output().unwrap();
        assert!(out.status.success(), "run failed: {}", String::from_utf8_lossy(&out.stderr));

        let png_bytes = fs::read(&png).unwrap();
        assert_eq!(&png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        for path in [&csv, &hcsv, &rcsv] {
            let text = fs::read_to_string(path).unwrap();
            assert!(!text.contains("NaN"), "NaN in CSV {path:?}");
            let mut lines = text.lines();
            let header_cols = lines.next().unwrap().split(',').count();
            for line in lines {
                assert_eq!(line.split(',').count(), header_cols, "ragged CSV row in {path:?}");
            }
        }
        csv
    };

    let c1 = run_once("run1", &[]);
    let c2 = run_once("run2", &[]);
    let c3 = run_once("run3_gpot", &["--g-eff", "0.6", "--rho-crit", "2.5"]);
    assert_eq!(fs::read(&c1).unwrap(), fs::read(&c2).unwrap(), "identical runs must be byte-identical");
    assert_ne!(fs::read(c1).unwrap(), fs::read(c3).unwrap(), "g-eff/rho-crit overrides had no effect on CSV");
}
