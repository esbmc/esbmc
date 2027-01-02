struct Z;

fn main() {
    let mut n = 0;
    for _ in vec![Z, Z] {
        n += 1;
    }
    assert!(n < 2);
}
