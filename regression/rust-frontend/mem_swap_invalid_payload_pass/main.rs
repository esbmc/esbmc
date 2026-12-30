fn main() {
    let mut a: Result<char, String> = Ok('a');
    let mut b: Result<char, String> = Err(String::new());
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xd800);
    if let Ok(c) = &mut a {
        unsafe { *(c as *mut char as *mut u32) = x };
    }
    std::mem::swap(&mut a, &mut b);
    assert!(a.is_err() && matches!(b, Ok(c) if c as u32 == x));
}
