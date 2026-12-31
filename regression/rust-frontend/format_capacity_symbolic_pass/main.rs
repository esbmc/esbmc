fn main() {
    let n = esbmc::any_u8();
    let s = format!("{n}{n:?}{n:?}");
    assert!(s.capacity() == if n >= 100 { 16 } else { 8 });
}
