fn main() {
    let parts = [vec![Box::new(1u8)], vec![Box::new(2)]];
    let s = parts.concat();
    assert!(*s[1] == 2);
    assert!(["a", "b"].join("-").len() == 3);
}
