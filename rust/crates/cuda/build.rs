fn main() {
    println!("cargo::rustc-check-cfg=cfg(buck_build)");
}
