#[unsafe(no_mangle)]
extern "C" fn bcmp(_: *const u8, _: *const u8, _: usize) -> i32 {
    1
}

// Fails natively with `-O`: rustc compiles `==` to a call of this `bcmp`.
fn main() {
    let a = [1u8, 2, 3, 4, 5];
    let b = std::hint::black_box(a);
    assert!(a[..] == b[..]);
}
