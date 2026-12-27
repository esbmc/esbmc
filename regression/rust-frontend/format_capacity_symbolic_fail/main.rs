fn main() {
    let n = esbmc::any_u8();
    let s = format!("{n}{n:?}{n:?}");
    assert!(s.capacity() == 8);
}
