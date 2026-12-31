fn main() {
    let n = esbmc::any_u8();
    let mut v = vec![(n, 7u32), (2, 9)].into_boxed_slice().into_vec();
    v.push((3, 11));
    let mut it = IntoIterator::into_iter(v.into_boxed_slice());
    assert!(it.next_back() == Some((3, 11)));
    assert!(it.next() != Some((5, 7)));
}
