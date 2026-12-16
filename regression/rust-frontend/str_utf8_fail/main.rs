fn main() {
    let s = "aé";
    let i = esbmc::any_usize();
    esbmc::assume(i < s.len());
    assert!(s.as_bytes()[i] != 0xA9);
}
