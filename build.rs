fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // ONNX Runtime's CoreML objects call ___isPlatformVersionAtLeast, which
        // comes from clang's runtime and is dropped by std under LTO.
        println!("cargo:rustc-link-arg=-fapple-link-rtlib");
    }
}
