fn main() {
    let b: Box<[u8]> = Box::new([1, 2]);
    let v = vec![b; 2];
    assert!(v[1][1] == 2);
}
