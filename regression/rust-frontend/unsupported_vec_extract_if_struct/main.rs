struct P(u8, u32);
fn main() {
    let mut v = vec![P(1, 2), P(3, 4)];
    let n = v.extract_if(.., |p| p.0 == 1).count();
    assert!(n == 1);
}
