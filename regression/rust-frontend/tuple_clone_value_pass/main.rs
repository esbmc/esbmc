fn twice<T: Clone>(t: &T, f: fn(&T) -> T) -> (T, T) {
    (f(t), t.clone())
}

fn main() {
    let t = (esbmc::any_u8(), esbmc::any_i32());
    assert!(twice(&t, Clone::clone) == (t, t));
    assert!(Some(&t).map(Clone::clone) == Some(t));
    assert!(Some(&t).cloned() == Some(t));
    let v = vec![(t.0, Box::new(t.1)), (3, Box::new(4))].clone();
    assert!(v.len() == 2 && v[0].0 == t.0 && *v[0].1 == t.1 && v[1].0 == 3 && *v[1].1 == 4);
}
