// The `()` lies at the start of `a`, where no other object can be.
#[repr(C)]
struct S((), u8);
fn main() {
    let (a, b) = (S((), 1), 3u8);
    assert!(a.1 == 1);
    assert!(&raw const a.0 != (&raw const b).cast());
    assert!(&raw const a.0 == (&raw const a.1).cast());
}
