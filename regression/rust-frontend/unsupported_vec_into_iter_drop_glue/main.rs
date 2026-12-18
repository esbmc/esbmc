fn main() {
    let mut v: Vec<Box<u8>> = Vec::new();
    v.push(Box::new(1));
    let mut it = v.into_iter();
    assert!(it.next().is_some());
}
