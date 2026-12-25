fn main() {
    let e: Option<u32> = Some(1);
    let p = &raw const e as *const u32;
    let x = unsafe { p.add(2).read() };
    assert!(x == x);
}
