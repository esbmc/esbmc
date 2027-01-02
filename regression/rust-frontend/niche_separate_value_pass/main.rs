enum K<'a> {
    A(&'a u8, char),
    B(u8),
    C,
}
fn value(k: &K) -> u8 {
    match k {
        K::A(r, _) => **r,
        K::B(n) => *n,
        K::C => 0,
    }
}

fn main() {
    let (x, y) = (esbmc::any_u8(), 9u8);
    let mut k = K::A(&x, 'a');
    if esbmc::any_bool() {
        k = K::A(&y, 'b');
    }
    let before = value(&k);
    assert!(before == x || before == y);
    if let K::A(_, c) = &mut k {
        unsafe { *(c as *mut char) = 'c' };
    }
    // The reference beside the niche still points at x or y.
    assert!(value(&k) == before);
    k = K::B(x);
    assert!(value(&k) == x);
    k = K::C;
    assert!(value(&k) == 0);
}
