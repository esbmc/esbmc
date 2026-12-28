// Payloads that hold pointers are kept side by side, so the object is larger
// than Rust's 16 bytes: this reads past its end.
enum E<'a> {
    A(&'a u32),
    B(&'a u64),
}
fn main() {
    let e = E::A(&1);
    let p = &raw const e as *const u64;
    let y = unsafe { p.add(2).read() };
    assert!(y == y);
    let _ = (e, E::B(&2));
}
