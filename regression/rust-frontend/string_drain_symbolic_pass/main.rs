fn main() {
    let (from, to) = (esbmc::any_u8() as usize, esbmc::any_u8() as usize);
    esbmc::assume(from <= to && to <= 3);
    let mut s = String::from("abc");
    s.drain(from..to);
    assert!(s.len() == 3 - (to - from));
    assert!(from == 0 || s.as_bytes()[0] == b'a');
    assert!(to == 3 || s.as_bytes()[s.len() - 1] == b'c');
}
