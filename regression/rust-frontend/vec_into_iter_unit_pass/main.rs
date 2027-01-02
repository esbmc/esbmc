fn main() {
    let mut v: Vec<()> = Vec::new();
    v.push(());
    let mut it = v.into_iter();
    assert!(it.next().is_some());
    assert!(it.next().is_none());
}
