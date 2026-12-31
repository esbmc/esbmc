#![feature(nonzero_from_mut)]
use std::num::NonZero;

fn main() {
    let old = esbmc::any_i16();
    let new = esbmc::any_i16();
    esbmc::assume(new != 0);
    let mut x = old;
    match NonZero::from_mut(&mut x) {
        Some(n) => {
            assert!(old != 0 && n.get() == old);
            *n = NonZero::new(new).unwrap();
            assert!(x == new);
        }
        None => assert!(old == 0 && x == 0),
    }

    let mut wide = [1u128 << 64, 5];
    let i = if esbmc::any_bool() { 0 } else { 1 };
    let n = NonZero::from_mut(&mut wide[i]).unwrap();
    *n = NonZero::new(7).unwrap();
    assert!(wide[i] == 7 && wide[1 - i] != 7);
}
