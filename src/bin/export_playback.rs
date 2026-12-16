use rustmusiclooper::audio;
use std::io::Write;

fn main() {
    let path = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav";
    let audio = audio::load(path).expect("load");
    println!(
        "rate={} ch={} total_samples={} trim_offset={}",
        audio.rate, audio.n_channels, audio.total_samples, audio.trim_offset
    );
    println!("playback[0:5] = {:?}", &audio.playback[0..10]);
    println!("playback[-10:] = {:?}", &audio.playback[audio.playback.len()-10..]);

    // Write raw f32 interleaved (stereo) to a binary file
    let mut f = std::fs::File::create(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\rs_glinted_playback.bin")
        .expect("create bin");
    let bytes: Vec<u8> = audio.playback.iter().flat_map(|&v| v.to_le_bytes()).collect();
    f.write_all(&bytes).expect("write");
    println!("saved rs_glinted_playback.bin ({} bytes)", audio.playback.len() * 4);
}
