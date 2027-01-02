fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x <= 0x10FFFF || x >= 0xFFFF_FFFE);
    let mut o = [Some(Some('a')); 2];
    let k = esbmc::any_usize();
    esbmc::assume(k < 2);
    unsafe { *(&raw mut o[k] as *mut u32) = x };
    let some = o[k].is_some();
    assert!(some == (x != 0xFFFF_FFFE));
}
