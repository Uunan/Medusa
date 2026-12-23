fn main() {
    let root = std::env::current_dir().unwrap().join(".local/llama");
    if !root.exists() {
        return;
    }
    println!("cargo:rerun-if-changed=src/native.c");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    let out = std::env::var("OUT_DIR").unwrap();
    let bin = root.join("build/bin");
    assert!(std::process::Command::new("clang")
        .args([
            "-O2",
            "-I.local/llama/include",
            "-I.local/llama/ggml/include",
            "-c",
            "src/native.c",
            "-o",
            &format!("{out}/native.o")
        ])
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-arg={out}/native.o");
    println!("cargo:rustc-link-search={}", bin.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", bin.display());
    for lib in ["llama", "ggml-base", "ggml"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
