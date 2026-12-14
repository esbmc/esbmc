fn first(s: &[u8]) -> u8 {
    s[0]
}

fn main() {
    let a = [1u8, 2, 3];
    assert!(first(&a[1..]) == 2);
}
