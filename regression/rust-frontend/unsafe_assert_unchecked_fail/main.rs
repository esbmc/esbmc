use std::hint::assert_unchecked;

fn main() {
    let x = esbmc::any_u8();
    unsafe { assert_unchecked(x < 10) };
}
