// A `()` between two fields takes no space between them.
#[repr(C)]
struct S {
    a: u16,
    unit: (),
    units: [(); 3],
    b: u16,
}
fn main() {
    let x = esbmc::any_u16();
    let mut s = S { a: 1, unit: (), units: [(); 3], b: x };
    let p = &raw mut s as *mut u16;
    assert!(unsafe { *p.add(1) } == x);
    unsafe { *p.add(1) = 5 };
    assert!(s.b == 5 && s.a == 1 && s.unit == ());
    assert!(s.units.len() == 3);
}
