// The address is a multiple of the alignment, not of twice the alignment.
#[repr(align(64))]
struct A(u8);
fn main() {
    let a = A(1);
    assert!(a.0 == 1);
    assert!((&raw const a) as usize % 128 == 0);
}
