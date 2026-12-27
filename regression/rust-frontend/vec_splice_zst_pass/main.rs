#[derive(Clone, Copy, PartialEq)]
struct Z;

fn main() {
    let mut v = vec![Z, Z, Z];
    v.splice(1..2, [Z, Z, Z]);
    assert!(v.len() == 5);
    v.splice(..4, []);
    assert!(v.len() == 1);
}
