// esbmc#13151: `x` is live from either pattern to the shared arm.
enum E {
    A(u8),
    B(u16, u8),
    C(u8),
}

fn get(e: E) -> u8 {
    match e {
        E::A(x) | E::B(_, x) | E::C(x) => x,
    }
}

fn main() {
    let v = esbmc::any_u8();
    let w = unsafe { *(&raw const v) };
    assert!(get(E::A(w)) == v);
    assert!(get(E::B(9, w)) == v);
    assert!(get(E::C(w)) == v);
}
