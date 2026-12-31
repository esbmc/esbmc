// The number of collected elements is counted although none occupies memory.
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 2);
    let v: Vec<()> = (0..n).map(|_| ()).collect();
    assert!(v.len() < 2);
}
