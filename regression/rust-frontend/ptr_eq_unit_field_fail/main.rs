// The `()` lies at the end of `a`, which may be the start of `b`.
#[repr(C)]
struct S(u8, ());
fn main() {
    let (a, b) = (S(1, ()), 3u8);
    assert!(a.0 == 1);
    assert!(&raw const a.1 != (&raw const b).cast());
}
