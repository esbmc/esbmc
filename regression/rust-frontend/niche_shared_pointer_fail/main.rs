enum E {
    A(char, u32),
    B(u32),
    C,
}

fn main() {
    let x = esbmc::any_u32();
    let e = [E::A('a', 1), E::B(x), E::C];
    assert!(size_of::<E>() == 8);
    let p = e.as_ptr();
    let last = unsafe { p.byte_add(16) };
    assert!(matches!(unsafe { &*last }, E::A(..)));
    let v = vec![E::C, E::B(x), E::A('b', x)];
    assert!(matches!(v[2], E::A('b', y) if y == x));
    assert!(matches!(v[1], E::B(y) if y == x));
}
