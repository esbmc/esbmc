fn main() {
    let f: fn(u8) -> usize = |x| format!("{x:>0$}", 1).len();
    assert!(f(1) == 1);
}
