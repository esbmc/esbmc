fn main() {
    let e: Option<bool> = Some(true);
    let p = (&raw const e).cast::<u8>();
    let y = unsafe { p.add(1).read() };
    assert!(y == y);
}
