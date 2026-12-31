#[repr(align(4))]
struct Z;

fn main() {
    let mut it = vec![Z, Z, Z].into_iter();
    assert!(it.next_back().is_some());
    assert!(it.len() == 2);
    assert!(it.nth(1).is_some());
    assert!(it.next_back().is_none());
}
