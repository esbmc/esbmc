fn make(x: u32) -> char {
    let mut c = 'a';
    unsafe { *(&raw mut c as *mut u32) = x };
    c
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF));
    assert!(make(x) as u32 == x);
}
