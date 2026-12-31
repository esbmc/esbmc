fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 128);
    let mut s = String::from("a");
    s.push(char::from(x));
    let t = s.clone();
    s.remove(0);
    assert!(t.len() == 2 && t.as_bytes()[0] == b'a' && t.as_bytes()[1] == x);
    assert!(s.len() == 1 && s.as_bytes()[0] == x);
    assert!(String::new().clone().is_empty());
}
