use std::cmp::Ordering;

fn main() {
    let a = [0x80u8, 0];
    let b = [0x7fu8, 1];
    let (sa, sb): (&[u8], &[u8]) = (&a, &b);
    assert!(sa.cmp(sb) == Ordering::Less);
}
