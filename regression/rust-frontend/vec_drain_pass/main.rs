fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let mut v = vec![1, a[0], a[1], 4, 5];
    let mut it = v.drain(1..3);
    assert!(it.len() == 2 && it.as_slice()[1] == a[1]);
    assert!(it.next() == Some(a[0]));
    assert!(it.next() == Some(a[1]));
    assert!(it.next().is_none());
    drop(it);
    assert!(v == [1, 4, 5]);
    v.push(6);
    assert!(v.len() == 4 && v[3] == 6);
}
