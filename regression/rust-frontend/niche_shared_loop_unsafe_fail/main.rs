// The tag is in a union, so plain BMC does not see the loop end.
enum E {
    A(u32, char),
    B(u8),
    C,
}

fn main() {
    let mut e = E::B(3);
    let mut n = 0;
    while let E::B(k) = e {
        n += 1;
        e = if k == 0 { E::C } else { E::B(k - 1) };
    }
    let p = &raw const e;
    assert!(matches!(unsafe { &*p }, E::C));
    assert!(n == 5);
    let _ = E::A(1, 'x');
}
