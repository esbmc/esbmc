fn main() {
    let s = String::from("abc");
    let i = esbmc::any_u8() as usize;
    esbmc::assume(i < 4);
    assert!(s.as_bytes()[i] != 0);
}
