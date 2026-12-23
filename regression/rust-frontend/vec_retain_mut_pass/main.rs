fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut v = vec![x, y];
    v.retain_mut(|e| {
        *e ^= 1;
        *e != 0
    });
    let kept = (x != 1) as usize + (y != 1) as usize;
    assert!(v.len() == kept);
    if x == 1 && y != 1 {
        assert!(v[0] == y ^ 1);
    }
}
