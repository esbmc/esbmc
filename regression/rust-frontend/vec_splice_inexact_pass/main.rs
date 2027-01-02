fn main() {
    let mut v = vec![1u8, 2, 3];
    v.splice(1..2, [4u8, 5, 6, 7].into_iter().filter(|x| x % 2 == 0 || *x == 7));
    assert!(v == [1, 4, 6, 7, 3]);
}
