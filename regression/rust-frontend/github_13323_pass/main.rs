fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF));
    let mut c = 'a';
    unsafe { *(&raw mut c as *mut u32) = x };
    let d = c;
    assert!(d as u32 == x);
}
