enum E {
    A(bool),
}
fn main() {
    let mut e = E::A(true);
    let p = &raw mut e;
    unsafe {
        (p as *mut u8).write(esbmc::any_u8());
        let E::A(x) = p.read();
        assert!(x == x);
    }
}
