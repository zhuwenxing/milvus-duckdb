use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=KNOWHERE_DIR");
    println!("cargo:rerun-if-env-changed=KNOWHERE_LIB_DIR");

    let lib_dir = env::var("KNOWHERE_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let root = env::var("KNOWHERE_DIR").unwrap_or_else(|_| "/opt/knowhere".to_string());
            PathBuf::from(root).join("lib")
        });

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=knowhere_c");
    // Ensure unit tests and local binaries resolve libknowhere_c.so + transitive Conan libs.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
}
