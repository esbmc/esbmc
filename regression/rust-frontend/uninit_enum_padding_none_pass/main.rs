fn main() {
    let x: Option<u32> = Some(5);
    let p = &raw const x as *const u8;
    let v = unsafe { *p.add(4) };
    assert!(v == 5);
}
