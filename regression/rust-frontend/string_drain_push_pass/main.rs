fn main() {
    let c = esbmc::any_u8();
    esbmc::assume(c < 128);
    let mut s = String::from("a");
    s.push(c as char);
    s.drain(0..1);
    assert!(s.len() == 1);
    assert!(s.as_bytes()[0] == c);
}
