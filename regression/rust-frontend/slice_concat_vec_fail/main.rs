fn main() {
    let x = esbmc::any_u8();
    let s = [vec![1], vec![x, 2]].concat();
    assert!(s[1] != 77);
}
