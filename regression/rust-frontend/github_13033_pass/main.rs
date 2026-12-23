#[repr(C, packed)]
struct P {
    b: u8,
    a: u32,
}
fn addr(x: &P) -> usize {
    &raw const *x as usize
}
fn main() {
    let x = esbmc::any_u8();
    let p = P {
        b: x,
        a: u32::from(x),
    };
    assert!((&raw const p.a) as usize - addr(&p) == 1);
    assert!(size_of::<P>() == 5 && align_of::<P>() == 1);
    assert!(p.b == x && p.a == u32::from(x));
}
