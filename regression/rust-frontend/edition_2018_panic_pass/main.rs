// Before 2021 the only argument of `panic!` is its message, not a format string.
fn main() {
    let x = esbmc::any_u8();
    if x > 250 {
        esbmc::assume(false);
        panic!("{}");
    }
    assert!(x <= 250, "{x}");
}
