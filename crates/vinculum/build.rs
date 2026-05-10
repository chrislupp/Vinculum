use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.join("..").join("..");
    let repo_root = repo_root.canonicalize().expect("failed to resolve Vinculum repo root");

    let eigen_include = if let Ok(dir) = env::var("EIGEN3_INCLUDE_DIR") {
        dir
    } else if let Ok(lib) = pkg_config::probe_library("eigen3") {
        lib.include_paths
            .first()
            .expect("eigen3 pkg-config found but no include path")
            .to_str()
            .unwrap()
            .to_string()
    } else {
        panic!("Cannot find Eigen3. Set EIGEN3_INCLUDE_DIR or install eigen3 pkg-config.");
    };

    let src_dir = repo_root.join("src");
    let sources = [
        "derivative_system.cpp",
        "graph.cpp",
        "scc.cpp",
        "condensation.cpp",
        "relevance.cpp",
        "adjoint.cpp",
        "forward.cpp",
        "vinculum_c.cpp",
    ];

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .include(repo_root.join("include"))
        .include(&eigen_include)
        .opt_level(3);

    for src in &sources {
        build.file(src_dir.join(src));
    }

    build.compile("vinculum_c");

    println!("cargo:rerun-if-changed=build.rs");
    for src in &sources {
        println!("cargo:rerun-if-changed={}", src_dir.join(src).display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("include").display()
    );
}
