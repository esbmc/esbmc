fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut v = vec![x, y];
    v.retain_mut(|e| {
        *e ^= 1;
        *e != 0
    });
    if v.len() == 1 {
        assert!(v[0] == x ^ 1);
    }
}
