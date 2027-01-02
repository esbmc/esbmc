fn main() {
    let (a, b) = (esbmc::any_i32(), esbmc::any_i32());
    let mut v = vec![a, b];
    let mut calls = 0;
    v.sort_by(|x, y| {
        calls += 1;
        y.cmp(x)
    });
    assert!(calls == 1);
    assert!(v[0] >= v[1]);
    assert!((v[0] == a && v[1] == b) || (v[0] == b && v[1] == a));
}
