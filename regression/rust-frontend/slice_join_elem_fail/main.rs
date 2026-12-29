fn main() {
    let x = esbmc::any_u16();
    let s = [vec![1, 2], vec![3]].join(&x);
    assert!(s[2] != 1000);
}
