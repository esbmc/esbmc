#![feature(nonzero_ops)]
use std::num::NonZero;

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    esbmc::assume(x != 0);
    let a = NonZero::new(x).unwrap();
    esbmc::assume(x.checked_add(y).is_some());
    let s = unsafe { a.unchecked_add(y) };
    assert!(s.get() == x + y);
    let b = esbmc::any_i8();
    esbmc::assume(b != 0 && (-8..8).contains(&b));
    let c = unsafe { NonZero::new(b).unwrap().unchecked_mul(NonZero::new(4i8).unwrap()) };
    assert!(c.get() == b * 4);
}
