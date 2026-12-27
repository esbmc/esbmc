fn main() {
    let mut v = vec![1u8, 2, 3, 4];
    let mut splice = v.splice(..3, [5]);
    assert!(splice.len() == 3);
    assert!(splice.next_back() == Some(3));
    assert!(splice.next() == Some(2));
    drop(splice);
    assert!(v == [5, 4]);
}
