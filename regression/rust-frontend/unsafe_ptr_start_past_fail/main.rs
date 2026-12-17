fn main() {
    let a = [esbmc::any_u8(); 4];
    let p = &raw const a as *const u8;
    let out = p.wrapping_add(6);
    let r = unsafe { out.sub(2) };
    let _ = r;
}
