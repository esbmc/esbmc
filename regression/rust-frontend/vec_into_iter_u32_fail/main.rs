fn main() {
    let mut v: Vec<u32> = Vec::new();
    v.push(0x01020304);
    let mut it = v.into_iter();
    assert!(it.next() == Some(0x01020305));
}
