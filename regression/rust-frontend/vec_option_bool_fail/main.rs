fn main() {
    let b = esbmc::any_bool();
    let v = vec![('a', None), ('b', Some(b))];
    assert!(v[1].0 == 'b');
    assert!(v[1].1 != Some(true));
}
