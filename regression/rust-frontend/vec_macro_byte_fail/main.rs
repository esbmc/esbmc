fn main() {
    let v = vec![0xABu8; 4];
    assert!(v[0] == 0xAB && v[3] == 0xAB);
    assert!(v[3] == 0xAC);
}
