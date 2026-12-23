#[repr(C, packed)]
struct P {
    a: u32,
    b: u8,
}
fn addr(x: &P) -> usize {
    &raw const *x as usize
}
fn main() {
    let x = esbmc::any_u8();
    let p = P {
        a: u32::from(x),
        b: x,
    };
    assert!((&raw const p.b) as usize - addr(&p) == 4);
    assert!(size_of::<P>() == 5 && align_of::<P>() == 1);
    assert!(p.b == x && p.a == u32::from(x));
}
