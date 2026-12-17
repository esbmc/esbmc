fn main() {
    let n = esbmc::any_u32();
    if let Some(c) = char::from_u32(n) {
        assert!(c as u32 == n);
    } else {
        assert!(n > 0x10FFFF || (n >= 0xD800 && n <= 0xDFFF));
    }
}
