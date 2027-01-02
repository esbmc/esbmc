fn main() {
    let c = esbmc::any_char();
    let mut buffer = [0xff; 4];
    let n = c.encode_utf8(&mut buffer).len();
    let text = unsafe { std::str::from_utf8_unchecked(&buffer[..n]) };
    assert!(text.chars().next() == Some(c));
}
