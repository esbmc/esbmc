fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut v = vec![a[0], a[1], a[2]];
    let mut e = v.extract_if(1..4, |x| *x > 100);
    let x = e.next();
    drop(e);
    assert!(x.is_none() || v.len() == 2);
}
