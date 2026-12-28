// `Option<bool>` is 1 byte: this reads past its end.
fn main() {
    let e: Option<bool> = Some(true);
    let p = &raw const e as *const u8;
    let y = unsafe { p.add(1).read() };
    assert!(y == y);
}
