fn main() {
    let a = esbmc::any_u8();
    let mut v = vec![1u8, a, 3, 4];
    let w: Vec<u8> = v.drain(1..=2).collect();
    assert!(w == [a, 3]);
    let mut u = vec![9u8];
    u.extend(v.drain(..));
    assert!(u == [9, 1, 4] && v.is_empty());
}
