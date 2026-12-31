fn main() {
    let mut v = [(0u8, 0u16); 21];
    v[0].0 = 1;
    v.sort();
    assert!(v[20].0 == 1);
}
