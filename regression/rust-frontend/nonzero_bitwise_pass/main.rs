#![feature(nonzero_bitwise)]
use std::num::NonZero;

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 0);
    let a = NonZero::new(x).unwrap();
    assert!(a.reverse_bits().get() == x.reverse_bits());
    assert!(a.count_ones().get() == x.count_ones());
    assert!(a.rotate_left(3).get() == x.rotate_left(3));
    assert!(a.rotate_right(3).rotate_left(3) == a);
    assert!(a.to_be().get() == x.to_be());
    assert!(NonZero::<u8>::from_be(a).get() == u8::from_be(x));
    assert!(a.swap_bytes() == a);
    assert!(NonZero::new(0x0102u16).unwrap().swap_bytes().get() == 0x0201);
}
