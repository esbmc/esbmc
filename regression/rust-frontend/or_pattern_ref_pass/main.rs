enum E {
    A(u8),
    B(u16, u8),
    C(u8),
}

fn bump(e: &mut E) {
    match e {
        E::A(x) | E::B(_, x) | E::C(x) => unsafe {
            let p = x as *mut u8;
            *p = (*p).wrapping_add(1);
        },
    }
}

fn main() {
    let v = esbmc::any_u8();
    let next = v.wrapping_add(1);
    let mut a = E::A(v);
    bump(&mut a);
    assert!(matches!(a, E::A(x) if x == next));
    let mut b = E::B(9, v);
    bump(&mut b);
    assert!(matches!(b, E::B(9, x) if x == next));
    let mut c = E::C(v);
    bump(&mut c);
    assert!(matches!(c, E::C(x) if x == next));
}
