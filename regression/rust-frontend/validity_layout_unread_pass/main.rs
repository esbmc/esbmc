// The payload of `Err` is read alone, and never the `char` beside it.
fn main() {
    let x = esbmc::any_u32();
    let mut pair: (Result<char, String>, Result<char, Box<u32>>) = (Ok('a'), Err(Box::new(x)));
    if let Ok(c) = &mut pair.0 {
        unsafe { *(c as *mut char as *mut u32) = x };
    }
    let p = &pair as *const (Result<char, String>, Result<char, Box<u32>>);
    assert!(matches!(unsafe { &(*p).1 }, Err(n) if **n == x));
    assert!(unsafe { (*p).0.is_ok() });
}
