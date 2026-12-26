fn main() {
    let f: fn(u8) -> usize = |x| format!("{x:>4}").len();
    assert!(f(1) == 4);
}
