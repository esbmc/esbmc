fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x > 0x10FFFF);
    let c = unsafe { char::from_u32_unchecked(x) };
    assert!(c as u32 == x);
}
