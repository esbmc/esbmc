fn main() {
    let (x, y) = (esbmc::any_i8(), esbmc::any_i8());
    let mut v = [Box::new(x), Box::new(y)];
    v.sort();
    assert!(v[0] <= v[1]);
    assert!(*v[0] == x.min(y));

    let mut w = [Box::new(5), Box::new(9), Box::new(3)];
    w.sort();
    assert!(*w[0] == 3 && *w[1] == 5 && *w[2] == 9);
}
