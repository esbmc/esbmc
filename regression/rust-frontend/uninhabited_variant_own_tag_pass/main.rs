enum Void {}
#[allow(dead_code)]
#[repr(u8)]
enum E {
    A,
    B(Void),
    C,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x == 0 || x == 2);
    let p = &raw const x as *const E;
    let c = unsafe { matches!(*p, E::C) };
    assert!(c == (x == 2));
    let _ = [E::A, E::C];
}
