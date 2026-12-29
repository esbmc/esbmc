fn main() {
    let mut o = None;
    let some = esbmc::any_bool();
    let address = if some {
        Box::into_raw(Box::new(7u32))
    } else {
        std::ptr::null_mut()
    };
    unsafe { *(&raw mut o as *mut *mut u32) = address };
    let p: Option<Box<u32>> = o;
    assert!(p.is_some() == some);
    assert!(p.is_none_or(|b| *b == 7));
}
