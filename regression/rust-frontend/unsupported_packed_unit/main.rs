// A `()` takes a byte here, so the struct is not laid out as in Rust.
#[repr(C, packed)]
struct P {
    a: u32,
    u: (),
    b: u8,
}
fn main() {
    let p = P { a: 1, u: (), b: 2 };
    assert!((&raw const p) as usize % 4 == 0);
    assert!(p.b == 2 && p.u == ());
}
