// `to_mut` clones borrowed contents once and leaves the original as it was.
use std::borrow::Cow;

fn main() {
    let x = esbmc::any_u8();
    let a = [x, 2];
    let mut c = Cow::Borrowed(&a[..]);
    if x > 9 {
        c.to_mut()[0] = 9;
        let copy = c.as_ptr();
        c.to_mut()[1] = 3;
        assert!(c.as_ptr() == copy);
    }
    assert_eq!(matches!(c, Cow::Owned(_)), x > 9);
    assert!(c[0] == x.min(9) && c[1] == if x > 9 { 3 } else { 2 });
    assert!(a[0] == x && a[1] == 2);
}
