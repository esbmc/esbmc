// `repr(u32)` and `repr(C)` fix the tag and the payload's offset.
#[repr(u32)]
#[derive(Clone, Copy)]
enum E {
    A(u32) = 5,
    B(u8) = 9,
}
#[repr(C)]
#[derive(Clone, Copy)]
enum F {
    A(u8),
    B(u64),
}
fn main() {
    let x = esbmc::any_u8();
    let e = E::B(x);
    let p = &raw const e as *const u32;
    assert!(unsafe { p.read() } == 9);
    assert!(unsafe { (p.add(1) as *const u8).read() } == x);
    let f = F::A(x);
    let p = &raw const f as *const u8;
    assert!(unsafe { p.add(8).read() } == x);
    let _ = (E::A(1), F::B(2));
}
