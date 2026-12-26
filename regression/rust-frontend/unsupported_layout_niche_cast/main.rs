// An enum with a niche and data in two variants is larger in ESBMC than in
// Rust: this reads past its end.
enum E {
    A(char, u32),
    B(u32),
    C,
}
fn main() {
    let e = [E::A('a', 1), E::C];
    let p = &raw const e[1] as *const u32;
    let y = unsafe { p.add(2).read() };
    assert!(y == y);
}
