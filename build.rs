use std::path::Path;
use std::process::Command;

fn main() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("vendor/duccfft");
    let build_dir = src_dir.join("build");
    std::fs::create_dir_all(&build_dir).unwrap();

    // Find vcvars64.bat
    let vcvars_candidates = [
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
    ];
    let vcvars = vcvars_candidates
        .iter()
        .find(|p| Path::new(p).exists())
        .expect("MSVC vcvars64.bat not found. Install Visual Studio with C++ workload.");

    // Object files
    let objs = [
        "fft_inst1.obj",
        "fft_inst2.obj",
        "mav.obj",
        "threading.obj",
        "string_utils.obj",
        "ducc_fft.obj",
    ];
    let all_exist = objs.iter().all(|o| build_dir.join(o).exists());

    if !all_exist {
        // Write a batch file that sets up MSVC env and compiles
        let mut bat_lines = vec![
            format!("call \"{}\"", vcvars),
            "cl /nologo /EHsc /O2 /std:c++17 /arch:AVX /DNDEBUG /MD /GS-".to_string(),
        ];
        // Add include path
        let inc = src_dir.join("src");
        bat_lines.push(format!("/I\"{}\"", inc.display()));
        // Add source files
        for f in [
            "src/ducc0/fft/fft_inst1.cc",
            "src/ducc0/fft/fft_inst2.cc",
            "src/ducc0/infra/mav.cc",
            "src/ducc0/infra/threading.cc",
            "src/ducc0/infra/string_utils.cc",
            "ducc_fft.cc",
        ] {
            let p = src_dir.join(f);
            bat_lines.push(format!("\"{}\"", p.display()));
        }
        bat_lines.push(format!("/Fo\"{}\\\"", build_dir.display()));
        let bat = build_dir.join("build_ducc.bat");
        std::fs::write(&bat, bat_lines.join(" ")).unwrap();
        let out = Command::new("cmd")
            .args(["/C", &bat.to_string_lossy()])
            .output()
            .expect("failed to run MSVC compiler");
        if !out.status.success() {
            panic!(
                "MSVC compilation failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    // Tell Cargo to link the object files
    for o in &objs {
        let p = build_dir.join(o);
        println!("cargo:rustc-link-arg={}", p.display());
    }

    // Tell Cargo to re-run if source changes
    println!("cargo:rerun-if-changed=vendor/duccfft/ducc_fft.cc");
    println!("cargo:rerun-if-changed=vendor/duccfft/src");
}
