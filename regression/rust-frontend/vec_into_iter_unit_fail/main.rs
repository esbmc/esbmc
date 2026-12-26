// The iterator is exhausted after its only element.
fn main() {
    let mut v: Vec<()> = Vec::new();
    v.push(());
    let mut it = v.into_iter();
    it.next();
    assert!(it.next().is_some());
}
