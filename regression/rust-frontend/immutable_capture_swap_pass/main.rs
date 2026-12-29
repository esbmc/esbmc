fn adder(x: u32) -> impl Fn() -> u32 {
    move || unsafe { *(&raw const x) }
}

fn main() {
    let (a, b) = (esbmc::any_u32(), esbmc::any_u32());
    let mut f = adder(a);
    let mut g = adder(b);
    std::mem::swap(&mut f, &mut g);
    assert!(f() == b && g() == a);
}
