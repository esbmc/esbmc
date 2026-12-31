fn main() {
    let b = vec![(), ()].into_boxed_slice();
    let e = Vec::<u16>::with_capacity(3).into_boxed_slice();
    assert!(b.len() == 2 && e.is_empty());
    assert!(b.into_vec().len() == 2 && e.into_vec().capacity() == 0);
}
