// An enum with a niche, data in two variants and a pointer is larger in ESBMC
// than in Rust: this reads past its end.
enum E {
    A(char, u32, &'static u32),
    B(u32),
    C,
}
fn main() {
    let e = [E::A('a', 1, &1), E::C];
    let p = &raw const e[1] as *const u32;
    let y = unsafe { p.add(4).read() };
    assert!(y == y);
}
