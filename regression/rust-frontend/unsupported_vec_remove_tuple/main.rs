fn main() {
    let mut v = vec![(1u8, 2u16), (3, 4)];
    v.remove(0);
    assert!(v[0].0 == 3);
}
