fn main() {
    let x = esbmc::any_u16();
    let s = [vec![1, 2], vec![], vec![3]].join(&x);
    assert!(s == [1, 2, x, x, 3]);
    assert!([[x]].join(&9) == [x]);
    let none: [Vec<u16>; 0] = [];
    assert!(none.join(&x).is_empty());
}
