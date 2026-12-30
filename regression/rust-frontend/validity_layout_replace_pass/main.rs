fn main() {
    let mut r: Result<char, String> = Ok('a');
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xd800);
    if let Ok(c) = &mut r {
        unsafe { *(c as *mut char as *mut u32) = x };
    }
    let old = std::mem::replace(&mut r, Err(String::new()));
    assert!(r.is_err() && matches!(old, Ok(_)));
}
