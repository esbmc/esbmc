fn main() {
    let x = esbmc::any_i32();
    let sep = [x, 0];
    let s = [vec![1], vec![2, 3], vec![]].join(&sep[..]);
    assert!(s == [1, x, 0, 2, 3, x, 0]);
    assert!([[1], [2]].join(&[][..]) == [1, 2]);
}
