static mut X: Option<u32> = None;
fn main() {
    let p = &raw const X as *const u8;
    let v = unsafe { *p.add(4) };
    assert!(v == v);
}
