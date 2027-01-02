use std::cmp::Ordering;

fn main() {
    let x = esbmc::any_i8();
    let y = esbmc::any_i8();
    let o = x.cmp(&y);
    assert!((o == Ordering::Less) == (x < y));
    assert!((o == Ordering::Equal) == (x == y));
    assert!((o == Ordering::Greater) == (x > y));
    assert!(x.partial_cmp(&y) == Some(o));
    let u = esbmc::any_u8();
    assert!(u.cmp(&3) != Ordering::Less || u < 3);
}
