fn main() {
    let a = esbmc::any_u8();
    let mut v = vec![Box::new(a), Box::new(2), Box::new(3)];
    let first = v.remove(0);
    assert!(*first == a && *v[0] == 2 && *v[1] == 3);
    v.insert(0, first);
    assert!(*v[0] == a && *v[1] == 2 && *v[2] == 3);
    assert!(*v.swap_remove(0) == a && *v[0] == 3 && *v[1] == 2);
}
