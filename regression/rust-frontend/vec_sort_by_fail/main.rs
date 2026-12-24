fn main() {
    let mut v = vec![esbmc::any_i32(), esbmc::any_i32()];
    v.sort_by(|x, y| y.cmp(x));
    assert!(v[0] <= v[1]);
}
