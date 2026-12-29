#[derive(Clone, PartialEq)]
struct Z;

fn main() {
    let mut n = 0;
    for z in vec![Z, Z] {
        assert!(z == Z);
        n += 1;
    }
    assert!(n == 2);
    let w: Vec<u8> = vec![Z, Z].into_iter().map(|_| 7).collect();
    assert!(w.len() == 2 && w[1] == 7);
}
