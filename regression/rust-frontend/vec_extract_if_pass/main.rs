fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut v = vec![a[0], a[1], a[2]];
    let mut e = v.extract_if(.., |x| *x > 100);
    let x = e.next();
    drop(e);
    if a[0] <= 100 && a[1] > 100 {
        assert!(x == Some(a[1]));
        assert!(v.len() == 2 && v[0] == a[0] && v[1] == a[2]);
    }
}
