fn main() {
    let v = vec![(esbmc::any_u8(), 2u8); 2];
    assert!(v[1].0 == 2);
}
