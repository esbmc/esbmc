struct Z;

fn main() {
    let mut v = vec![Z, Z, Z];
    v.drain(1..);
    assert!(v.len() == 1);
}
