fn main() {
    let (from, to) = (esbmc::any_u8() as usize, esbmc::any_u8() as usize);
    esbmc::assume(from <= to && to <= 3);
    let mut s = String::from("abc");
    s.drain(from..to);
    assert!(from == to || s.is_empty() || s.as_bytes()[0] == b'a');
}
