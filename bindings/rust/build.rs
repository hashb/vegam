use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    // docs.rs builds offline without Eigen; rustdoc does not link native
    // libraries and cxx's proc macro needs no build-script output.
    if env::var_os("DOCS_RS").is_some() {
        return;
    }

    for path in [
        "CMakeLists.txt",
        "VERSION",
        "cmake",
        "src",
        "include",
        "bindings/rust/CMakeLists.txt",
        "bindings/rust/bridge.cpp",
        "bindings/rust/bridge.hpp",
        "bindings/rust/ffi.rs",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    for var in [
        "CMAKE_PREFIX_PATH",
        "Eigen3_DIR",
        "FETCHCONTENT_SOURCE_DIR_EIGEN",
        "VEGAM_FETCH_DEPENDENCIES",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    // Compile the generated bridge and the core together so all translation
    // units use the same Eigen headers, alignment flags and C++ runtime.
    let bridge = cxx_build::bridge("bindings/rust/ffi.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut config = cmake::Config::new("bindings/rust");
    config
        .profile("Release")
        .define("CXXBRIDGE_SOURCE", bridge.get_files().next().unwrap())
        .define("CXXBRIDGE_INCLUDE", out.join("cxxbridge/include"));
    for var in ["FETCHCONTENT_SOURCE_DIR_EIGEN", "VEGAM_FETCH_DEPENDENCIES"] {
        if let Some(value) = env::var_os(var) {
            config.define(var, value);
        }
    }
    let dst = config.build();
    println!("cargo:rustc-link-search=native={}/lib", dst.display());
    println!("cargo:rustc-link-lib=static=vegam");
}
