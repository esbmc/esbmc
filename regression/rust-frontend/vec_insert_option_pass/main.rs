fn main() {
    let old = [Some(esbmc::any_u8()), None, Some(3)];
    let mut v = vec![old[0], old[1], old[2]];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 3);
    v.insert(i, Some(9));
    assert!(v.len() == 4 && v[i] == Some(9));
    assert!(v[0] == if i == 0 { Some(9) } else { old[0] });
    assert!(i > 1 || v[2] == old[1]);
    assert!(i == 3 || v[3] == old[2]);
}
