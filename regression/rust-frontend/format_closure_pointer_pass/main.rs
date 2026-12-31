fn main() {
    let f: fn(u8) -> usize = |x| format!("{x}").len();
    assert!(f(1) == 1);
}
