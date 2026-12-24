// esbmc#13151: only the second assertion can fail, and only for 200.
enum E {
    A(u8),
    B(u8),
}

fn get(e: E) -> u8 {
    match e {
        E::A(x) | E::B(x) => x,
    }
}

fn main() {
    let v = esbmc::any_u8();
    let w = unsafe { *(&raw const v) };
    assert!(get(E::A(w)) == v);
    assert!(get(E::A(w)) != 200);
}
