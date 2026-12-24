// A pointer to a packed field is not aligned for the field's type.
#[repr(C, packed)]
struct P {
    a: u32,
    b: u8,
}
fn main() {
    let p = P { a: 1, b: 2 };
    assert!(p.b == 2);
    let a = unsafe { *(&raw const p.a) };
    assert!(a == 1);
}
