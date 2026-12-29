fn main() {
    let x = esbmc::any_u8();
    let s = [vec![x, 1], vec![], vec![2]].concat();
    assert!(s == [x, 1, 2]);
    assert!([[x, 3], [4, x]].concat() == [x, 3, 4, x]);
    let parts: [&[u8]; 2] = [&[x], &[5, 6]];
    assert!(parts.concat() == [x, 5, 6]);
    let none: [Vec<u8>; 0] = [];
    assert!(none.concat().is_empty());
}
