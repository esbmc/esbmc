fn main() {
    let f: fn(u8) -> usize = |x| format!("{x:é>3}").len();
    assert!(f(1) == 1);
}
