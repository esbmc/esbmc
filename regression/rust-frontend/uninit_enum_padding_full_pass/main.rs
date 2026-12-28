fn main() {
    let x: Result<u32, u32> = if esbmc::any_bool() { Ok(1) } else { Err(1) };
    let y = x;
    let p = &raw const y as *const u8;
    let v = unsafe { *p.add(4) };
    assert!(v == 1);
}
