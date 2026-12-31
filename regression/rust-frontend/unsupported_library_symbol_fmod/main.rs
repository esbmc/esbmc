#[unsafe(no_mangle)]
extern "C" fn fmodf(_: f32, _: f32) -> f32 {
    7.0
}

// Fails natively: rustc compiles `%` to a call of this `fmodf`.
fn main() {
    let x = std::hint::black_box(5.0f32);
    assert!(x % 3.0 == 2.0);
}
