// The struct ends after five bytes.
#[repr(C, packed)]
struct P {
    a: u32,
    u: (),
    b: u8,
}
fn main() {
    let p = P { a: 1, u: (), b: 2 };
    assert!(p.a == 1 && p.b == 2 && p.u == ());
    let q = &raw const p as *const u8;
    let y = unsafe { *q.wrapping_add(5) };
    assert!(y == y);
}
