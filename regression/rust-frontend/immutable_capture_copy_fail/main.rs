fn main() {
    let x = [1u8, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let f = Box::new(move |v: [u8; 2]| {
        let p = &x[i] as *const u8 as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, 1) };
        x[i]
    });
    assert!(f([9, 9]) == 9);
}
