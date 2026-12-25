fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF));
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let mut pair = (0u8, ['a'; 3]);
    unsafe { *(&raw mut pair.1[i] as *mut u32) = x };
    let c = pair.1[i];
    assert!(c as u32 == x);
}
