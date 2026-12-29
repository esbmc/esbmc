fn main() {
    let mut v: Vec<u8> = Vec::new();
    v.push(1);
    let mut it = v.into_iter();
    it.next();
    assert!(it.len() == 1);
}
