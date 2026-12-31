#[unsafe(no_mangle)]
extern "C" fn sincos(_: f64, sin: &mut f64, cos: &mut f64) {
    *sin = 9.0;
    *cos = 9.0;
}

// Fails natively with `-O`: LLVM merges `sin` and `cos` into a call of this `sincos`.
fn main() {
    let x = std::hint::black_box(0.0f64);
    let (sin, cos) = (x.sin(), x.cos());
    assert!(sin <= 1.0 && cos <= 1.0);
}
