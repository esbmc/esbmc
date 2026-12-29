enum E {
    A([u8; 2]),
    B(u8, [u8; 2]),
}

fn second(e: E) -> u8 {
    match e {
        E::A(x) | E::B(_, x) => {
            let p = &raw const x;
            unsafe { (*p)[1] }
        }
    }
}

fn main() {
    let v = esbmc::any_u8();
    assert!(second(E::A([1, v])) == v);
    assert!(second(E::B(3, [4, v])) == v);
}
