fn main() {
    let c = esbmc::any_char();
    let d = c as u8 as char;
    assert!(d == c);
}
