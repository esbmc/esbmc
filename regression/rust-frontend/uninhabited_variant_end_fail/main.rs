// `E` is 4 bytes: this reads past the end of the array.
enum Void {}
#[allow(dead_code)]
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
