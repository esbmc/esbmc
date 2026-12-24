fn main() {
    let (a, b, c) = (esbmc::any_i16(), esbmc::any_i16(), esbmc::any_i16());
    let mut v = [a, b, c];
    v[1..].sort_unstable_by(|x, y| y.cmp(x));
    assert!(v[0] == a);
    assert!(v[1] >= v[2]);
    assert!(v[1] == b || v[1] == c);
}
