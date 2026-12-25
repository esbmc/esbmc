#[repr(C, packed)]
struct P {
    a: u32,
    b: u8,
}
fn addr(x: &P) -> usize {
    &raw const *x as usize
}
fn main() {
    let p = P { a: 1, b: 2 };
    let c: u8 = 3;
    assert!(addr(&p) % 4 == 0);
    assert!(c == 3 && p.b == 2);
}
