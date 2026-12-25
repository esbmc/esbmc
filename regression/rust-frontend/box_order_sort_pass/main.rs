fn main() {
    let (x, y) = (esbmc::any_i8(), esbmc::any_i8());
    let mut v = [Box::new(x), Box::new(y), Box::new(3)];
    v.sort();
    assert!(v[0] <= v[1] && v[1] <= v[2]);
    assert!(*v[0] == x.min(y).min(3));
}
