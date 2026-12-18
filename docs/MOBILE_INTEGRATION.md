# Mobile Flutter Integration Design

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Flutter App (Dart)                       │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Isolate (background thread)                          │ │
│  │    - Audio bytes → FFI → Rust → JSON → Playback       │ │
│  └────────────────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────────────────┤
│                    Platform Layer (FFI)                     │
│  ┌─────────────────────┐  ┌─────────────────────────────┐  │
│  │  iOS: cdylib (.a)   │  │  Android: cdylib (.so)      │  │
│  │  librustmusiclooper │  │  librustmusiclooper         │  │
│  └─────────────────────┘  └─────────────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                    Rust Core Library                        │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  detect_loop_points_from_bytes(bytes, params)          │ │
│  │  - Audio decode (symphonia)                            │ │
│  │  - STFT (duccfft, SIMD)                                │ │
│  │  - Chroma extraction (f32)                             │ │
│  │  - Beat detection (PLP)                                │ │
│  │  - Loop pair scoring (f32)                             │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## 2. FFI Interface Design

### 2.1 Current Public API (Rust)

```rust
// Main entry points
pub fn detect_loop_points(path: &str, params: &Params) -> Result<AnalysisOutput>
pub fn detect_loop_points_from_bytes(bytes: &[u8], params: &Params) -> Result<AnalysisOutput>

// FFI wrapper (already in lib.rs)
#[no_mangle]
pub extern "C" fn rustmusiclooper_analyze(data: *const u8, len: usize, params_json: *const c_char) -> *mut c_char
#[no_mangle]
pub extern "C" fn rustmusiclooper_free_string(ptr: *mut c_char)
```

### 2.2 Recommended FFI Boundary

**Option A: JSON-based (current, recommended for v1)**
- Simple, language-agnostic
- Slight serialization overhead (~1-2ms for typical output)
- No shared memory complexity

**Option B: Binary struct (for performance-critical apps)**
- Define a fixed-size C-compatible struct
- Zero-copy, faster
- More complex to maintain

For BGM loop detection, **Option A (JSON)** is sufficient since:
- Analysis takes 5-25 seconds (dominates latency)
- Output is small (<10KB JSON)
- Simplicity > micro-optimization

### 2.3 FFI Function Signatures

```rust
// Input: raw audio bytes + params as JSON
// Output: JSON string (caller must free with rustmusiclooper_free_string)
#[no_mangle]
pub extern "C" fn rustmusiclooper_analyze(
    data: *const u8,
    len: usize,
    params_json: *const c_char,  // e.g., {"min_loop_duration":10,"max_loop_duration":120}
) -> *mut c_char;  // NULL on error, otherwise JSON

#[no_mangle]
pub extern "C" fn rustmusiclooper_analyze_version() -> *const c_char;  // "0.1.0"

#[no_mangle]
pub extern "C" fn rustmusiclooper_free_string(ptr: *mut c_char);
```

**JSON Output Schema:**
```json
{
  "meta": {
    "rate": 44100,
    "n_channels": 2,
    "total_samples": 6974400,
    "total_duration": 158.15,
    "trim_offset": 12000,
    "n_pairs": 295
  },
  "pairs": [
    {
      "loop_start_sample": 441000,
      "loop_end_sample": 882000,
      "loop_start_seconds": 10.0,
      "loop_end_seconds": 20.0,
      "score": 0.998
    }
  ]
}
```

## 3. Cross-Compilation Setup

### 3.1 Cargo Targets

```toml
# Cargo.toml (add)
[lib]
name = "rustmusiclooper"
crate-type = ["cdylib", "rlib"]  # cdylib for mobile, rlib for tests

[target.'cfg(target_os = "ios")'.dependencies]
# iOS-specific deps (none needed currently)

[target.'cfg(target_os = "android")'.dependencies]
# Android-specific deps (none needed currently)
```

### 3.2 iOS Cross-Compilation

**Prerequisites:**
- macOS with Xcode installed
- `rustup target add aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios`
- `cargo-ios` or manual `cargo build --target`

**Build:**
```bash
# Release build for device (arm64)
cargo build --target aarch64-apple-ios --release

# Output: target/aarch64-apple-ios/release/librustmusiclooper.dylib
# For static linking (preferred): target/aarch64-apple-ios/release/librustmusiclooper.a
```

**Static Link Configuration (build.rs):**
```rust
// Force static linking on iOS
println!("cargo:rustc-link-lib=static=std");
println!("cargo:rustc-link-lib=static=pthread");
```

**Xcode Integration:**
1. Copy `librustmusiclooper.a` to `ios/Classes/`
2. Add to `Podfile` or Xcode project
3. Import in Objective-C/Swift via bridging header

### 3.3 Android Cross-Compilation

**Prerequisites:**
- Android NDK installed
- `rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android`
- NDK toolchain in PATH

**Build:**
```bash
export NDK_HOME=/path/to/ndk
export PATH=$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH

# Release build for arm64
cargo build --target aarch64-linux-android --release

# Output: target/aarch64-linux-android/release/librustmusiclooper.so
```

**Gradle Integration:**
1. Copy `.so` files to `app/src/main/jniLibs/{abi}/`
2. Load in Kotlin/Java: `System.loadLibrary("rustmusiclooper")`
3. Call via JNI

### 3.4 MSVC Runtime Dependency (Windows)

**Issue:** Current build produces DLLs that depend on MSVC C++ runtime (`MSVCP140.dll`, `VCRUNTIME140.dll`).

**Solution for Windows desktop (not mobile):**
- Bundle MSVC runtime with app, OR
- Use static linking: `/MT` instead of `/MD`

**Mobile impact:** None (iOS/Android use different toolchains)

## 4. Background Processing Strategy

### 4.1 Flutter Isolate Architecture

```dart
// lib/audio_analyzer.dart
import 'dart:isolate';
import 'dart:ffi';
import 'dart:typed_data';
import 'dart:convert';
import 'package:ffi/ffi.dart';

class AudioAnalyzer {
  final SendPort _receivePort;
  final ReceivePort _receivePort;

  AudioAnalyzer() {
    _receivePort = ReceivePort();
  }

  Future<AnalysisResult> analyze(
    Uint8List audioBytes, {
    double minLoopDuration = 10.0,
    double maxLoopDuration = 120.0,
  }) async {
    final receivePort = ReceivePort();
    final port = IsolateNamePort(
      IsolateName(
        'audioAnalyzer',
        (int portId) async {
          await Isolate.spawn(
            _analyzeInIsolate,
            [receivePort.sendPort, audioBytes, minLoopDuration, maxLoopDuration],
          );
          return portId;
        },
      ),
    );

    return await receivePort.first as AnalysisResult;
  }

  static void _analyzeInIsolate(List<dynamic> args) {
    final (sendPort, bytes, minDur, maxDur) = args;
    
    // Call FFI
    final result = _callRustAnalyze(bytes, minDur, maxDur);
    
    sendPort.send(result);
  }
}
```

### 4.2 Threading in Rust (Internal)

The Rust library is single-threaded by default (duccfft threading disabled via `DUCC0_NO_FFT_CACHE`).

**For mobile performance:**
- duccfft can use multiple threads for FFT
- Enable threading: remove `DUCC0_NO_FFT_CACHE` define
- Configure thread count via `ducc_fftw_set_num_threads()`

**Recommendation:** Keep single-threaded for v1 (simpler, predictable performance). Enable threading in v2 if profiling shows bottleneck.

## 5. Performance & Memory Analysis

### 5.1 Measured Performance (Desktop, x86_64, Release)

| File | Duration | Time | Peak Mem | Pairs |
|------|----------|------|----------|-------|
| armageddon.m4a | 153.6s | 7.8s | 11.7MB | 294 |
| babbler.m4a | 524.9s | 25.0s | 13.0MB | 109 |
| backtonormal.m4a | 93.7s | 3.3s | 13.0MB | 632 |
| epicjazzymoods.m4a | 180.0s | 8.8s | 13.2MB | 750 |
| impression.m4a | 161.7s | 7.3s | 13.4MB | 512 |

**Average: 45.9 ms per second of audio**
**Max peak memory delta: 2.8 MB** (excluding baseline)

### 5.2 Mobile Performance Estimation

**iOS (A15/A16 Bionic, ~3.5GHz, AVX not available, NEON SIMD):**
- duccfft uses NEON on ARM (not AVX)
- Expected: 1.5-2.5x slower than desktop
- Estimate: 69-115 ms per second of audio
- 3-minute track: ~30-60 seconds analysis

**Android (Snapdragon 8 Gen 2, ~3.2GHz, NEON SIMD):**
- Similar to iOS
- Estimate: 69-115 ms per second of audio
- 3-minute track: ~30-60 seconds analysis

**Memory:**
- Peak: ~15-20 MB for 3-minute track
- Acceptable for mobile (iOS: 1-2GB RAM, Android: 4-8GB RAM)
- No memory leaks (Rust ownership)

### 5.3 Optimization Opportunities

1. **Reduce max_loop_duration:** Default 120s → 60s (halves search space)
2. **Coarser grid:** `grid_step` 1024 → 2048 samples (4x fewer candidates)
3. **Early termination:** Stop scoring if best score > 0.99
4. **FFT threading:** Enable duccfft multi-threading (2-4x speedup)
5. **Lower resolution:** Analyze at 22050 Hz instead of native (2x speedup)

**Recommended defaults for mobile:**
```json
{
  "min_loop_duration": 10.0,
  "max_loop_duration": 60.0,
  "grid_step": 2048,
  "threshold": 0.9
}
```

## 6. Data Format for Playback Engine

### 6.1 Loop Pair Data

```rust
#[derive(Serialize, Deserialize, Clone)]
pub struct LoopPair {
    pub loop_start_sample: i64,
    pub loop_end_sample: i64,
    pub loop_start_seconds: f64,
    pub loop_end_seconds: f64,
    pub score: f64,
}
```

### 6.2 Playback Engine Integration

**Seamless looping strategy:**

1. **Pre-loop playback:** Play from `loop_start` to `loop_end`
2. **Loop:** When reaching `loop_end`, jump back to `loop_start`
3. **Fade-in/out (optional):** Crossfade at boundaries for extra smoothness

**Sample-based positioning (recommended):**
```dart
// In playback engine
final loopStart = pair.loop_start_sample;
final loopEnd = pair.loop_end_sample;
final loopDuration = loopEnd - loopStart;

// When current sample >= loopEnd:
player.seekToSample(loopStart);
```

**Time-based positioning (fallback):**
```dart
final loopStartTime = pair.loop_start_seconds;
final loopEndTime = pair.loop_end_seconds;

// When currentTime >= loopEndTime:
player.seekToTime(loopStartTime);
```

### 6.3 Zero-Crossing Alignment

The Rust implementation already performs zero-crossing alignment on loop points (matching Python). This ensures:
- No clicks/pops at loop boundaries
- Smooth amplitude transition

**Verification:** Test with audio player, listen for artifacts at loop points.

## 7. Testing Strategy

### 7.1 Unit Tests (Rust)

```rust
#[test]
fn test_mobile_params() {
    let params = Params {
        min_loop_duration: 10.0,
        max_loop_duration: 60.0,
        grid_step: 2048,
        threshold: 0.9,
        ..Default::default()
    };
    // Test with short audio
}

#[test]
fn test_ffi_json_roundtrip() {
    let bytes = load_test_audio();
    let result = rustmusiclooper_analyze(bytes, 10.0, 60.0);
    let json = unsafe { CStr::from_ptr(result).to_str().unwrap() };
    let output: AnalysisOutput = serde_json::from_str(json).unwrap();
    assert!(output.pairs.len() > 0);
}
```

### 7.2 Integration Tests (Flutter)

```dart
testWidgets('Analyze audio in isolate', (tester) async {
  final bytes = await File('test.mp3').readAsBytes();
  final analyzer = AudioAnalyzer();
  final result = await analyzer.analyze(bytes);
  
  expect(result.pairs.isNotEmpty, true);
  expect(result.pairs.first.score, greaterThan(0.8));
});
```

### 7.3 Performance Tests

```rust
#[test]
#[ignore] // Run manually
fn test_mobile_performance() {
    let audio = load_3min_track();
    let params = mobile_params();
    
    let start = Instant::now();
    let result = detect_loop_points_from_bytes(&audio, &params);
    let elapsed = start.elapsed();
    
    assert!(elapsed < Duration::from_secs(60)); // < 1x real-time
}
```

## 8. Build Configuration

### 8.1 Cargo.toml (Final)

```toml
[package]
name = "rustmusiclooper"
version = "0.1.0"
edition = "2021"

[lib]
name = "rustmusiclooper"
crate-type = ["cdylib", "rlib"]

[dependencies]
anyhow = "1.0"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
symphonia = { version = "0.5", features = ["mp3", "aac", "wav", "flac", "vorbis", "isomp4"] }
rustfft = "6.1"

[build-dependencies]
# None (duccfft compiled via build.rs)

[profile.release]
opt-level = 3
lto = true
codegen-units = 1
strip = true  # Remove debug symbols for mobile
```

### 8.2 build.rs (Cross-Compilation)

```rust
fn main() {
    // Detect target
    let target = std::env::var("TARGET").unwrap();
    let is_ios = target.contains("apple-ios");
    let is_android = target.contains("android");
    
    if is_ios {
        // iOS: static linking, no MSVC
        println!("cargo:rustc-link-lib=static=std");
        println!("cargo:rustc-link-lib=static=pthread");
    }
    
    if is_android {
        // Android: link against NDK libraries
        println!("cargo:rustc-link-lib=dylib=log");  // For logging
    }
    
    // Compile duccfft
    compile_duccfft();
}

fn compile_duccfft() {
    let target = std::env::var("TARGET").unwrap();
    
    cc::Build::new()
        .file("vendor/duccfft/ducc_fft.cc")
        .file("vendor/duccfft/fft_inst1.cc")
        .file("vendor/duccfft/fft_inst2.cc")
        .file("vendor/duccfft/mav.cc")
        .file("vendor/duccfft/threading.cc")
        .file("vendor/duccfft/string_utils.cc")
        .include("vendor/duccfft")
        .flag_if_supported("-O3")
        .flag_if_supported("-march=native")  // Only for desktop
        .flag_if_supported("-std=c++17")
        .compile("duccfft");
    
    if target.contains("apple-ios") || target.contains("android") {
        // ARM: enable NEON
        cc::Build::new()
            .flag("-march=armv8-a+neon")
            .compile("duccfft_arm");
    }
}
```

## 9. Security Considerations

### 9.1 Memory Safety

- Rust ownership system prevents most memory bugs
- No C++ exceptions (duccfft uses C API)
- No unchecked pointer arithmetic

### 9.2 Input Validation

```rust
pub fn detect_loop_points_from_bytes(bytes: &[u8], params: &Params) -> Result<AnalysisOutput> {
    // Validate input size
    if bytes.len() < 1000 {
        return Err(anyhow!("Audio too short"));
    }
    if bytes.len() > 100_000_000 {  // 100MB max
        return Err(anyhow!("Audio too large"));
    }
    
    // Validate params
    params.validate()?;
    
    // Decode and analyze
}
```

### 9.3 FFI Safety

- All FFI functions return `*mut c_char` (caller must free)
- No dangling pointers (Rust ownership)
- Error handling via NULL return + optional error message buffer

## 10. Deployment Checklist

### 10.1 Pre-Release

- [ ] Cross-compile for iOS (arm64) and Android (arm64, x86_64)
- [ ] Test on physical devices (iOS 15+, Android 8+)
- [ ] Profile memory usage (Instruments/Android Studio)
- [ ] Profile CPU usage (ensure < 100% on single core)
- [ ] Test with various audio formats (MP3, M4A, WAV, FLAC)
- [ ] Test with various durations (30s, 3min, 10min)
- [ ] Verify loop points are musically correct
- [ ] Check for audio artifacts at loop boundaries
- [ ] Test background processing (no UI freeze)
- [ ] Verify memory is freed after analysis

### 10.2 App Store Requirements

- [ ] Privacy policy (audio analysis happens on-device, no data sent)
- [ ] App transport security (not applicable, on-device)
- [ ] No background audio processing (complies with App Store guidelines)

## 11. Future Enhancements

### 11.1 v1.1

- [ ] Enable duccfft multi-threading
- [ ] Add progress callback (via FFI)
- [ ] Support streaming input (chunked analysis)
- [ ] Add audio format detection (return codec info)

### 11.2 v2.0

- [ ] Binary data format (zero-copy)
- [ ] Shared memory for large audio
- [ ] WebAssembly support (browser)
- [ ] Real-time loop detection (streaming)
- [ ] GPU acceleration (Metal/Vulkan)

## 12. Troubleshooting

### 12.1 Common Issues

**Issue: "undefined symbol: rustmusiclooper_analyze" on iOS**
- Solution: Ensure `librustmusiclooper.a` is added to Xcode project and linked
- Check "Other Linker Flags" includes `-ObjC`

**Issue: "dlopen failed: library not found" on Android**
- Solution: Ensure `.so` is in `jniLibs/{abi}/` and `extractNativeLibs` is set correctly
- Check `build.gradle` has `ndk { abiFilters 'arm64-v8a', 'x86_64' }`

**Issue: Analysis takes > 5 minutes on 3-minute track**
- Solution: Reduce `max_loop_duration` to 60s, increase `grid_step` to 2048
- Check if audio is high-bitrate (320kbps vs 128kbps)

**Issue: Out of memory on low-end Android device**
- Solution: Downsample audio to 22050 Hz before analysis
- Add memory limit check (abort if > 50MB)

### 12.2 Debugging Tools

- **iOS:** Instruments (Allocations, Time Profiler)
- **Android:** Android Studio (Profiler, Logcat)
- **Rust:** `RUST_LOG=debug` for verbose logging (add `env_logger` dependency)
