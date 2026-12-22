fn main() {
    let v = vec![Box::new(1u8), Box::new(2)];
    assert!(v.len() == 2);
}
