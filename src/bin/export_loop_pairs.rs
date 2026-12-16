//! Export Rust loop detection results for all test audio files.
//!
//! Usage:
//!     cargo run --release --bin export_loop_pairs

use rustmusiclooper::analysis::Params;
use rustmusiclooper::detect_loop_points;
use std::path::Path;

const AUDIO_DIR: &str = r"C:\Projects\Rust\rustmusiclooper_testaudiofile";

fn safe_tag(name: &str) -> String {
    let base = name.strip_prefix("test_audio_").unwrap_or(name);
    if let Some((stem, ext)) = base.rsplit_once('.') {
        let ext = ext.to_lowercase();
        if matches!(ext.as_str(), "wav" | "mp3" | "m4a" | "flac" | "ogg") {
            return format!("{}_{}", stem.replace('&', "_and_").replace(' ', "_"), ext);
        }
    }
    base.replace('&', "_and_").replace(' ', "_")
}

fn main() {
    let entries: Vec<String> = std::fs::read_dir(AUDIO_DIR)
        .expect("read audio dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|f| f.starts_with("test_audio_"))
        .filter(|f| f.ends_with(".wav") || f.ends_with(".mp3") || f.ends_with(".m4a"))
        .collect();

    let mut entries = entries;
    entries.sort();

    println!("Processing {} files...", entries.len());
    println!();

    let params = Params {
        min_duration_multiplier: 0.35,
        disable_pruning: true,
        ..Default::default()
    };

    let mut total_ok = 0;
    let mut total_fail = 0;

    for f in &entries {
        let path = Path::new(AUDIO_DIR).join(f);
        let tag = safe_tag(f);
        let out_path = Path::new(AUDIO_DIR).join(format!("rs_{}_loop.json", tag));

        let start = std::time::Instant::now();
        match detect_loop_points(path.to_str().unwrap(), &params) {
            Ok(output) => {
                let elapsed = start.elapsed().as_secs_f64();
                let rate = output.meta.rate;
                let bpm_note = if output.pairs.is_empty() {
                    "NO PAIRS".to_string()
                } else {
                    format!(
                        "top=({:.2}s-{:.2}s) score={:.4} n={}",
                        output.pairs[0].loop_start_seconds,
                        output.pairs[0].loop_end_seconds,
                        output.pairs[0].score,
                        output.pairs.len()
                    )
                };
                println!(
                    "  {:35} sr={:5} pairs={:4} {}  [{:.1}s]",
                    tag,
                    rate,
                    output.pairs.len(),
                    bpm_note,
                    elapsed
                );
                total_ok += 1;

                let json = serde_json::to_string_pretty(&output).unwrap();
                std::fs::write(&out_path, json).unwrap();
            }
            Err(e) => {
                let elapsed = start.elapsed().as_secs_f64();
                println!("  {:35} ERROR: {}  [{:.1}s]", tag, e, elapsed);
                total_fail += 1;
            }
        }
    }

    println!();
    println!("{}=", "=" .repeat(70));
    println!(
        "Summary: {}/{} files processed successfully",
        total_ok,
        total_ok + total_fail
    );
}
