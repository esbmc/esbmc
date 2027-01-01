fn main() {
    let (a, b) = (esbmc::any_u8(), esbmc::any_u8());
    let v = [a, b].repeat(5);
    assert!(v.len() == 10);
    let i = esbmc::any_usize();
    esbmc::assume(i < v.len());
    assert!(v[i] == if i % 2 == 0 { a } else { b });
}
