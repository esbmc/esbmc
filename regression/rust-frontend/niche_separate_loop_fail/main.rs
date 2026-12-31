// The tag propagates as a constant, so the loop ends without a bound.
enum E<'a> {
    A(&'a u32, char),
    B(u8),
    C,
}

fn main() {
    let x = 1;
    let mut e = E::B(3);
    let mut n = 0;
    while let E::B(k) = e {
        n += 1;
        e = if k == 0 { E::C } else { E::B(k - 1) };
    }
    let p = &raw const e;
    assert!(matches!(unsafe { &*p }, E::C));
    assert!(n == 3);
    let _ = E::A(&x, 'x');
}
