use std::{path::Path, process::Command};

use image::{Rgb, RgbImage};

fn command(weights: &Path, reference: &Path, candidate: &Path, task: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_qwen3-vl"));
    cmd.arg("--weights")
        .arg(weights)
        .arg("--reference")
        .arg(reference)
        .arg("--candidate")
        .arg(candidate)
        .args(["--task", task]);
    cmd
}

#[test]
fn missing_weights_do_not_emit_feedback() {
    let dir = tempfile::tempdir().unwrap();
    let output = command(
        &dir.path().join("missing"),
        Path::new("a.png"),
        Path::new("b.png"),
        "geometry",
    )
    .output()
    .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("weights"));
}

#[test]
#[ignore = "requires a local QWEN3_VL_WEIGHTS directory; performs real inference"]
fn compare_synthetic_renders() {
    let weights = std::env::var_os("QWEN3_VL_WEIGHTS").expect("set QWEN3_VL_WEIGHTS");
    let dir = tempfile::tempdir().unwrap();
    let reference = dir.path().join("reference.png");
    let candidate = dir.path().join("candidate.png");
    let white = Rgb([255u8; 3]);
    RgbImage::from_fn(256, 256, |x, y| {
        if x.abs_diff(128).pow(2) + y.abs_diff(128).pow(2) <= 90 * 90 {
            Rgb([220, 10, 10])
        } else {
            white
        }
    })
    .save(&reference)
    .unwrap();
    RgbImage::from_fn(256, 256, |x, y| {
        if (35..221).contains(&x) && (90..166).contains(&y) {
            Rgb([0, 30, 235])
        } else {
            white
        }
    })
    .save(&candidate)
    .unwrap();

    for task in ["geometry", "texture"] {
        let output = command(Path::new(&weights), &reference, &candidate, task)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let json: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|err| panic!("{err}: {}", String::from_utf8_lossy(&output.stdout)));
        if std::env::var("MAGE_BACKEND").as_deref() == Ok("vulkan")
            && std::env::var("MAGE_TRACE").as_deref() == Ok("1")
        {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let mut transfers = stderr.lines().filter(|s| s.starts_with("MAGE_TRANSFER "));
            let count = transfers.clone().count();
            assert!(count > 0, "no Vulkan transfers");
            assert!(transfers.all(|s| s.ends_with(" 0")), "CPU fallback");
            eprintln!("{task}: {count} Vulkan transfers");
        }
        eprintln!("{task}: {json}");
        assert_eq!(json.as_object().unwrap().len(), 3);
        assert!(json["accepted"].is_boolean());
        assert!(json["score"].as_u64().unwrap() <= 100);
        assert!(!json["reason"].as_str().unwrap().trim().is_empty());
    }
}
