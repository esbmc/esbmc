unsafe extern "C" {
    safe fn half(x: f64) -> f64;
}

fn main() {
    let fs: [extern "C" fn(f64) -> f64; 1] = [half];
    let x = fs[0](4.0);
    assert!(x != 2.0);
}
