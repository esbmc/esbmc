fn main() {
    let mut a: Result<char, String> = Ok('a');
    let mut b: Result<char, String> = Ok('b');
    if let Ok(c) = &mut a {
        unsafe { *(c as *mut char as *mut u32) = esbmc::any_u32() };
    }
    std::mem::swap(&mut a, &mut b);
    assert!(matches!(a, Ok('b')));
}
