fn main() {
    let c = esbmc::any_char();
    let n = c as u32;
    assert!(n <= 0x10FFFF);
    assert!(n < 0xD800 || n > 0xDFFF);
}
