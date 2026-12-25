fn main() {
    let a = esbmc::any_u8();
    let mut v: Vec<Box<u8>> = Vec::new();
    v.push(Box::new(a));
    v.push(Box::new(7));
    let last = v.pop().unwrap();
    assert!(*last == 7);
    assert!(v.len() == 1);
    assert!(*v[0] != 200);
}
