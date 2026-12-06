fn main() {
    slint_build::compile("ui/piston.slint").expect("compile Piston interface");

    // The exe icon. assets/piston.res is assets/piston.ico compiled with rc.exe (see
    // tools/make_icon.py); link.exe takes a .res as is, so the build needs no resource compiler.
    println!("cargo:rerun-if-changed=assets/piston.res");
    let target = |name: &str| std::env::var(name).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") == "windows" && target("CARGO_CFG_TARGET_ENV") == "msvc" {
        let res = std::path::Path::new(&target("CARGO_MANIFEST_DIR")).join("assets").join("piston.res");
        println!("cargo:rustc-link-arg-bins={}", res.display());
    }
}
