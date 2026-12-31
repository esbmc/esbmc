fn main() {
    let x: Option<u32> = None;
    let p = &raw const x as *const u8;
    let v = unsafe { *p.add(4) };
    let _v = v;
}
