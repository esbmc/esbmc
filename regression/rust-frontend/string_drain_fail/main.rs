fn main() {
    let c = esbmc::any_u8();
    esbmc::assume(c < 128);
    let mut s = String::from("ab");
    s.push(c as char);
    s.drain(0..2);
    assert!(s != "z");
}
