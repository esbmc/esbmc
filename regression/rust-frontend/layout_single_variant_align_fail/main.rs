#[repr(align(4))]
struct Bytes([u8; 8]);
enum E {
    A(u32),
}
fn main() {
    let b = Bytes([0; 8]);
    let p = unsafe { (&raw const b.0 as *const u8).add(1) } as *const E;
    let E::A(x) = unsafe { p.read() };
    assert!(x == x);
}
