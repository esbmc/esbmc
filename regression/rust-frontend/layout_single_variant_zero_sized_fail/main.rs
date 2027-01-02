enum One {
    Only,
}
fn main() {
    let e = One::Only;
    let p = &raw const e as *const u8;
    let y = unsafe { p.read() };
    assert!(y == y);
    let One::Only = e;
}
