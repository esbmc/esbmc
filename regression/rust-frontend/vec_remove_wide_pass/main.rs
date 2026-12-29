fn main() {
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    let c = esbmc::any_u32();
    let i = esbmc::any_u8() as usize;
    esbmc::assume(i < 3);
    let old = [a, b, c];
    let mut v = vec![a, b, c];
    let r = v.remove(i);
    assert!(r == old[i]);
    assert!(v[0] == if i == 0 { b } else { a });
    assert!(v[1] == if i == 2 { b } else { c });
}
