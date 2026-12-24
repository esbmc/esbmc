#[repr(C, packed)]
struct P {
    b: u8,
    a: u32,
}
fn set(p: &mut P, x: u32) {
    p.a = x;
    unsafe { (&raw mut p.a).write_unaligned(p.a ^ 1) };
}
fn main() {
    let x = u32::from(esbmc::any_u8());
    let mut p = P { b: 2, a: 1 };
    set(&mut p, x);
    let second = unsafe { (&raw const p).cast::<u8>().add(1) };
    assert!(unsafe { second.cast::<u32>().read_unaligned() } == x ^ 1);
    assert!(p.b == 2 && p.a == x ^ 1);
}
