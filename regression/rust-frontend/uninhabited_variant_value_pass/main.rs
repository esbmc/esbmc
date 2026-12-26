enum Void {}
// The tag values of C to D include one for B, which no `E` may hold.
#[allow(dead_code)]
enum E {
    A(bool),
    C,
    B(Void),
    D,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x <= 4 && x != 3);
    let p = &raw const x as *const E;
    let e = unsafe { p.read() };
    let d = matches!(e, E::D);
    assert!(d == (x == 4));
    let _ = [E::A(true), E::C, E::D];
}
