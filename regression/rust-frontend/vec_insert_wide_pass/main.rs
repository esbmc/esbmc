fn main() {
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    let c = esbmc::any_u32();
    let i = esbmc::any_u8() as usize;
    esbmc::assume(i <= 2);
    let mut v = vec![a, b];
    v.insert(i, c);
    assert!(v.len() == 3 && v[i] == c);
    assert!(v[0] == if i == 0 { c } else { a });
    assert!(v[2] == if i == 2 { c } else { b });
}
