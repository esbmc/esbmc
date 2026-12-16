#![feature(nonzero_bitwise)]
use std::num::NonZero;

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x != 0);
    let a = NonZero::new(x).unwrap();
    assert!(a.to_le().get() == x.to_le());
    assert!(NonZero::<u32>::from_le(a).get() == u32::from_le(x));
    assert!(a.to_le().get() != 0);

    let y = esbmc::any_i16();
    esbmc::assume(y != 0);
    let b = NonZero::new(y).unwrap();
    assert!(b.to_le().get() == y);
    assert!(NonZero::<i16>::from_le(b).get() == y);

    let z = esbmc::any_u128();
    esbmc::assume(z != 0);
    let c = NonZero::new(z).unwrap();
    assert!(c.to_le().get() == z);
}
