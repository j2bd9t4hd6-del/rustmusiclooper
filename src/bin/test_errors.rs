use rustmusiclooper::audio;

fn try_load(name: &str, path: &str) {
    match audio::load(path) {
        Ok(data) => {
            println!("{name}: OK (len={} rate={} ch={})", data.audio.len(), data.rate, data.n_channels);
        }
        Err(e) => {
            println!("{name}: ERROR: {e}");
        }
    }
}

fn main() {
    let dir = r"C:\Projects\Rust\rustmusiclooper_testaudiofile";
    try_load("empty", &format!("{dir}/test_empty.wav"));
    try_load("corrupted", &format!("{dir}/test_corrupted.wav"));
    try_load("short_1s", &format!("{dir}/test_short.wav"));
    try_load("nonexistent", &format!("{dir}/does_not_exist.wav"));
}
