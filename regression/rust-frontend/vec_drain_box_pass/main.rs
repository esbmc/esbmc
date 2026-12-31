fn main() {
    let a = esbmc::any_u8();
    let mut v = vec![Box::new(a), Box::new(2), Box::new(3)];
    let first = v.drain(..2).next();
    assert!(*first.unwrap() == a);
    assert!(v.len() == 1 && *v[0] == 3);
}
