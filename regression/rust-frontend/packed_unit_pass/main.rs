#[repr(C, packed)]
struct P {
    a: u32,
    u: (),
    b: u8,
}
fn main() {
    let x = esbmc::any_u8();
    let p = P { a: 1, u: (), b: x };
    assert!(p.a == 1 && p.b == x && p.u == ());
    let q = &raw const p as *const u8;
    assert!(unsafe { *q.add(4) } == x);
}
