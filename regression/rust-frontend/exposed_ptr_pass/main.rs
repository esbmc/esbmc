fn main() {
    let x = esbmc::any_u32();
    let a = &x as *const u32 as usize;
    assert!(unsafe { *(a as *const u32) } == x);

    let buf = [esbmc::any_u8(), esbmc::any_u8()];
    let b = &raw const buf as *const u8 as usize;
    assert!(unsafe { *((b + 1) as *const u8) } == buf[1]);

    let mut y = esbmc::any_u16();
    let w = &mut y as *mut u16 as usize as *mut u16;
    unsafe { *w = 7 };
    assert!(y == 7);

    assert!((0usize as *const u8).is_null());
    assert!(!(a as *const u32).is_null());
}
