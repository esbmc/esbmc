fn main() {
    let c = esbmc::any_char();
    let n = c as u32;
    if n > 0xD7FF {
        assert!(n != 0xE000);
    }
}
