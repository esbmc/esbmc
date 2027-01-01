static mut X: Option<u32> = Some(7);
fn main() {
    let p = &raw const X as *const u8;
    let v = unsafe { *p.add(4) };
    assert!(v == 7);
}
