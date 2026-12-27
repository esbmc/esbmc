fn main() {
    let mut v = vec![1u8, 2, 3, 4];
    let mut splice = v.splice(..3, [5]);
    assert!(splice.len() == 3);
    assert!(splice.next_back() == Some(3));
    assert!(splice.next() == Some(1) && splice.size_hint() == (1, Some(1)));
    drop(splice);
    assert!(v == [5, 4]);
}
