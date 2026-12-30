fn main() {
    let count = esbmc::any_usize();
    esbmc::assume(count <= 65536);
    let s = format!("{:.*}", count, "abc");
    assert!(s.len() == count.min(3));
}
