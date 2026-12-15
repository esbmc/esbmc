fn first(s: &[u8]) -> u8 {
    *s.iter().next().unwrap()
}

fn main() {
    let a = [1u8, 2, 3];
    assert!(first(&a) == 1);
}
