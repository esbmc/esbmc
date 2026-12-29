fn main() {
    let n = esbmc::any_u32();
    esbmc::assume(n >= 0xD000);
    if char::from_u32(n).is_some() {
        assert!(n < 0xE000 || n > 0x10FFFF);
    }
}
