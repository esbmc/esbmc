use std::borrow::Cow;

fn main() {
    let x = esbmc::any_u16();
    let v = vec![x, 2];
    let a: Cow<[u16]> = Cow::from(&v);
    let b: Cow<[u16]> = Cow::from(vec![x, 2]);
    assert!(a == b && a == v && b == &[x, 2][..]);
    let mut w: Vec<u16> = b.into();
    w[1] = 3;
    assert!(a[1] == 2 && w[0] == x);
    let c: Cow<[u16]> = w.iter().map(|x| x / 2).collect();
    assert!(c[0] == x / 2 && c[1] == 1);
    let mut n = Cow::Borrowed(&w[0]);
    *n.to_mut() ^= 1;
    assert!(*n == x ^ 1 && w[0] == x);
}
