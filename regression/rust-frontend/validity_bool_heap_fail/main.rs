fn main() {
    let p = Box::into_raw(Box::new(true));
    let x = esbmc::any_u8();
    unsafe { *(p as *mut u8) = x };
    let _b = unsafe { *p };
    drop(unsafe { Box::from_raw(p) });
}
