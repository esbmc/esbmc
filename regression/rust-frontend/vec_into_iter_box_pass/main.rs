fn main() {
    let mut v: Vec<Box<u8>> = Vec::new();
    v.push(Box::new(1));
    v.push(Box::new(2));
    v.push(Box::new(3));
    let mut it = v.into_iter();
    assert!(*it.next().unwrap() == 1);
}
