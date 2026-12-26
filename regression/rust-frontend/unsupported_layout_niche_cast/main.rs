// An enum with a niche and data in two variants is 8 bytes in Rust and larger
// in ESBMC: this reads past its end.
enum E {
    A(u32, char),
    B(u8),
    C,
}
fn main() {
    let e = [E::A(1, 'a'), E::C];
    let p = &raw const e[1] as *const u32;
    let y = unsafe { p.add(2).read() };
    assert!(y == y);
}
