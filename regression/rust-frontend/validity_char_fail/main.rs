fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x <= 0x10FFFF);
    let c = unsafe { *(&x as *const u32 as *const char) };
    assert!(c as u32 == x);
}
