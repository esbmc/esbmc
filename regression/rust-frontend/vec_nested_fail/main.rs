fn main() {
    let a = esbmc::any_u8();
    let mut v: Vec<Vec<u8>> = Vec::new();
    v.push(Vec::new());
    v[0].push(a);
    v.push(vec![1, 2]);
    assert!(v[1][1] == 2);
    assert!(v[0][0] != 200);
}
