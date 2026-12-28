fn main() {
    let mut v: Vec<u8> = Vec::new();
    v.push(1);
    let mut it = v.into_iter();
    assert!(it.next().is_some());
    let w: Vec<u8> = it.collect();
    assert!(w.len() == 0);
}
