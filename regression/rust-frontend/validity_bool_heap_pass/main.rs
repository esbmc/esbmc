fn main() {
    let p = Box::into_raw(Box::new(true));
    let x = esbmc::any_u8();
    esbmc::assume(x <= 1);
    unsafe { *(p as *mut u8) = x };
    let b = unsafe { *p };
    assert!(b == (x == 1));
    drop(unsafe { Box::from_raw(p) });
}
