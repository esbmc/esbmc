enum E {
    A(u8, u32),
}
fn main() {
    let e = E::A(1, 2);
    let p = &raw const e as *const u8;
    // rustc puts the u32 first, so bytes 5 to 7 are padding.
    let y = unsafe { p.add(5).read() };
    assert!(y == y);
    let E::A(_x, _y) = e;
}
