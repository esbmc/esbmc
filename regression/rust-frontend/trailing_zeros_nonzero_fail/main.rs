use std::num::NonZeroU8;

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 0);
    let n = NonZeroU8::new(x).unwrap().trailing_zeros();
    assert!(n < 7);
}
