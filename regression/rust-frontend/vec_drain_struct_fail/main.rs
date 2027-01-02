struct P(u8, u32);

fn main() {
    let mut v = vec![P(1, 10), P(2, 20), P(3, esbmc::any_u32())];
    v.drain(..2);
    assert!(v.len() == 1 && v[0].0 == 3);
    assert!(v[0].1 != 77);
}
