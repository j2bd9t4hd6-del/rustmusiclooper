//! Dump raw decoded PCM (f32 LE, interleaved channels) for decoder comparison.
//! Usage: diag_dump_pcm <audio_path> <out_prefix>

use rustmusiclooper::audio::load;
use std::io::Write;

fn write_f32(path: &str, data: &[f32]) {
    let mut f = std::fs::File::create(path).expect("create");
    for v in data {
        f.write_all(&v.to_le_bytes()).expect("write");
    }
    println!("wrote {} ({} samples, {} bytes)", path, data.len(), data.len() * 4);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: diag_dump_pcm <audio_path> <out_prefix>");
        std::process::exit(2);
    }
    let path = &args[1];
    let prefix = &args[2];

    let data = match load(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("load failed: {}", e);
            std::process::exit(1);
        }
    };

    println!("rate={} channels={} total_samples={}", data.rate, data.n_channels, data.total_samples);
    println!("trim_offset={} audio_len={}", data.trim_offset, data.audio.len());

    // Dump playback (interleaved, unnormalized) as f32 LE
    write_f32(&format!("{}.playback.f32", prefix), &data.playback);

    // Dump mono (channel mean, normalized) as f32 LE
    write_f32(&format!("{}.mono.f32", prefix), &data.mono);

    // Dump audio (trimmed, normalized mono) as f32 LE
    write_f32(&format!("{}.audio.f32", prefix), &data.audio);
}
