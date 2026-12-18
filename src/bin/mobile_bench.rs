//! Mobile performance benchmark: measures analysis time and peak memory
//! for various audio durations, simulating mobile use cases.

#[cfg(windows)]
#[link(name = "psapi")]
unsafe extern "system" {}

use rustmusiclooper::{detect_loop_points, analysis::Params};
use std::fs;
use std::time::Instant;

fn get_peak_memory_mb() -> f64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_faults: u64,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool: usize,
            quota_paged_pool: usize,
            quota_peak_non_paged_pool: usize,
            quota_non_paged_pool: usize,
            quota_peak_page_file: usize,
            quota_page_file: usize,
            peak_paged_pool_alloc: usize,
            paged_pool_alloc: usize,
            peak_non_paged_pool_alloc: usize,
            non_paged_pool_alloc: usize,
            page_fault_count: u32,
            minimum_working_set_size: usize,
            maximum_working_set_size: usize,
        }
        let mut pmc = ProcessMemoryCounters { cb: std::mem::size_of::<ProcessMemoryCounters>() as u32, ..Default::default() };
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc as *mut _ as *mut _, pmc.cb) };
        if ok != 0 {
            return pmc.peak_working_set_size as f64 / (1024.0 * 1024.0);
        }
        0.0
    }
    #[cfg(not(windows))]
    {
        let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
        for line in status.lines() {
            if let Some(v) = line.strip_prefix("VmPeak:") {
                let kb: usize = v.trim().split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                return kb as f64 / 1024.0;
            }
        }
        0.0
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn GetProcessMemoryInfo(hProcess: isize, ppsmem: *mut u8, cb: u32) -> u32;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).cloned().unwrap_or_else(|| "C:\\Projects\\Rust\\rustmusiclooper_testaudiofile".to_string());
    let params = Params::default();

    let files: Vec<String> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            let ext = name.rsplit('.').next().unwrap_or("").to_lowercase();
            if ["mp3", "m4a", "wav"].contains(&ext.as_str()) {
                e.path().to_string_lossy().to_string()
            } else {
                String::new()
            }
        })
        .filter(|s| !s.is_empty())
        .collect();

    println!("=== Mobile Performance Benchmark ===");
    println!("{:<40} {:>8} {:>10} {:>10} {:>10} {:>8}", "File", "Duration(s)", "Time(ms)", "PeakMem(MB)", "Pairs", "BestMs");
    println!("{}", "-".repeat(88));

    let mut total_time = 0.0f64;
    let mut total_duration = 0.0f64;
    let mut max_mem = 0.0f64;

    for f in &files {
        let before_mem = get_peak_memory_mb();
        let t0 = Instant::now();
        match detect_loop_points(f, &params) {
            Ok(out) => {
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let after_mem = get_peak_memory_mb();
                let mem_delta = (after_mem - before_mem).max(0.0);
                let duration_s = out.meta.total_duration;
                let best_ms = if !out.pairs.is_empty() { out.pairs[0].score } else { 0.0 };
                total_time += elapsed_ms;
                total_duration += duration_s;
                max_mem = max_mem.max(mem_delta);
                let name = f.rsplit('\\').next().unwrap_or(f);
                println!("{:<40} {:>8.1} {:>10.1} {:>10.1} {:>10} {:>8.2}", name, duration_s, elapsed_ms, after_mem, out.pairs.len(), best_ms);
            }
            Err(e) => {
                println!("{:<40} ERROR: {}", f.rsplit('\\').next().unwrap_or(f), e);
            }
        }
    }

    println!("{}", "-".repeat(88));
    if total_duration > 0.0 {
        println!("Average: {:.1} ms/s of audio (total {:.1}s / {:.1}ms)", total_time / total_duration, total_duration, total_time);
    }
    println!("Max peak memory delta: {:.1} MB", max_mem);
}
