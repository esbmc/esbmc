enum E {
    A(u8),
    B(u8),
}
fn main() {
    let mut p: *const u8 = std::ptr::null();
    let mut i = 0u8;
    while i < 3 {
        i += 1;
        let e = if esbmc::any_bool() { E::A(i) } else { E::B(i) };
        match e {
            E::A(x) | E::B(x) => {
                if i == 1 {
                    p = &raw const x;
                }
                if x == 2 && esbmc::any_bool() {
                    break;
                }
            }
        }
    }
    assert!(unsafe { *p } == 1);
}
