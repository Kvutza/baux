//! Direct `MTLCompiler` service compile probe (macOS + `metal` feature).

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn test_direct() {
    let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void probe(device float* x [[buffer(0)]], uint gid [[thread_position_in_grid]]) { x[gid] += 1.0f; }\n";
    let t0 = std::time::Instant::now();
    let lib = baux::apple_gpu::compile_direct(src).expect("direct compile");
    eprintln!("direct compile {} bytes in {:?}", lib.len(), t0.elapsed());
    assert_eq!(&lib[..4], b"MTLB");
    assert_eq!(&lib[lib.len() - 4..], b"ENDT");
    let t1 = std::time::Instant::now();
    let again = baux::apple_gpu::compile_direct(src).expect("direct compile 2");
    eprintln!("direct compile cached {:?}", t1.elapsed());
    assert_eq!(again, lib);
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
#[test]
fn test_direct() {}
