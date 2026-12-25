fn main() {
    let mut v = vec![(), (), (), ()];
    assert!(v.drain(1..3).count() == 2);
    assert!(v.len() == 2);
    v.drain(..1);
    assert!(v.len() == 1);
}
