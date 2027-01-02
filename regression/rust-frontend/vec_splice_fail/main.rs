fn main() {
    let x = esbmc::any_u32();
    let mut v = vec![1u32, 2, 3, 4];
    let removed: Vec<u32> = v.splice(1..3, [x, 6, 7]).collect();
    assert!(removed == [2, 3]);
    assert!(v == [1, x, 6, 4, 7]);
    v.splice(..4, [8]);
    assert!(v == [8, 4]);
    v.splice(2.., [9, 10]);
    assert!(v == [8, 4, 9, 10]);
    v.splice(1..1, []);
    assert!(v.len() == 4);
}
