fn main() {
    let a = esbmc::any_u8();
    let mut v = [Box::new(a), Box::new(2)];
    v.swap(0, 1);
    v.swap(1, 1);
    assert!(*v[0] == 2 && *v[1] == a);
}
