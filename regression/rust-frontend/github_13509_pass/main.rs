fn main() {
    let x = esbmc::any_u32();
    // A surrogate is no `char`, but rustc's range of the tag includes it.
    esbmc::assume(x <= 0x10FFFF || x == 0xFFFF_FFFF);
    let mut o = Some('a');
    unsafe { *(o.as_mut().unwrap() as *mut char as *mut u32) = x };
    let some = o.is_some();
    assert!(some == (x != 0xFFFF_FFFF));
}
