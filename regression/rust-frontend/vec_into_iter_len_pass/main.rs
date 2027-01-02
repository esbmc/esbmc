// `len` and `next` agree: the iterator shrinks by one per element and then ends.
fn main() {
    let mut v: Vec<u8> = Vec::new();
    v.push(esbmc::any_u8());
    let mut it = v.into_iter();
    assert!(it.len() == 1);
    assert!(it.next().is_some());
    assert!(it.len() == 0);
    assert!(it.next().is_none());
}
