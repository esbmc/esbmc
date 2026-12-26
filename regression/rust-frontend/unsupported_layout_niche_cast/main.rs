// An enum with an uninhabited variant is 4 bytes in Rust and larger in ESBMC:
// this reads past its end.
enum Void {}
enum E {
    A(char),
    B(Void),
    C,
}
fn main() {
    let e = [E::A('a'), E::C];
    let p = &raw const e[1] as *const u32;
    let y = unsafe { p.add(1).read() };
    assert!(y == y);
}
