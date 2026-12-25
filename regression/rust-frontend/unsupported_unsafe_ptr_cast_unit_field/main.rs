fn main() {
    let a = [(7u8, ()); 4];
    let p = &raw const a as *const u8;
    let q = unsafe { p.add(5) };
    let _ = unsafe { *q };
}
