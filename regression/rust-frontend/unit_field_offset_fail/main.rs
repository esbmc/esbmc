// The write goes to `b`: no byte lies between the fields.
#[repr(C)]
struct S {
    a: u8,
    unit: (),
    b: u8,
}
fn main() {
    let mut s = S { a: 1, unit: (), b: 2 };
    let p = &raw mut s as *mut u8;
    unsafe { *p.add(1) = 9 };
    assert!(s.b == 2);
}
