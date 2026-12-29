use std::num::NonZeroU32;

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x != 0);
    let n = NonZeroU32::new(x).unwrap().trailing_zeros();
    assert!(n < 32);
    assert!(n == x.trailing_zeros());
    assert!((x >> n) & 1 == 1);
    assert!(x & ((1u32 << n) - 1) == 0);
}
