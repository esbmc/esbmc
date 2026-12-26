#[repr(align(4))]
struct Z;

fn main() {
    let mut it = vec![Z, Z, Z].into_iter();
    it.next_back();
    assert!(it.len() == 3);
}
