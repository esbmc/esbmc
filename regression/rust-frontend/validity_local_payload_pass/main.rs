fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF));
    let mut r: Result<char, String> = Ok('a');
    if let Ok(c) = &mut r {
        unsafe { *(c as *mut char as *mut u32) = x };
    }
    let q = r;
    assert!(matches!(q, Ok(c) if c as u32 == x));
}
