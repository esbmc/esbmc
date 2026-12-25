fn main() {
    let mut v = vec![Box::new(1u8), Box::new(2), Box::new(3)];
    std::mem::forget(v.drain(1..2));
    assert!(v.len() == 1);
}
