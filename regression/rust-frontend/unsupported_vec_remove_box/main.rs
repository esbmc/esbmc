fn main() {
    let mut v = vec![Box::new(1u8), Box::new(2)];
    let first = v.remove(0);
    assert!(*first == 1);
}
