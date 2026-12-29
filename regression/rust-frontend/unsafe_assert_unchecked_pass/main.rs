use std::hint::assert_unchecked;

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 10);
    unsafe { assert_unchecked(x < 10) };
    assert!(x != 10);
}
