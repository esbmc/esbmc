// `to_mut` clones borrowed contents once and leaves the original as it was.
use std::borrow::Cow;

fn limit(values: &[u8]) -> Cow<'_, [u8]> {
    let mut out = Cow::Borrowed(values);
    let mut i = 0;
    while i < values.len() {
        if values[i] > 9 {
            out.to_mut()[i] = 9;
        }
        i += 1;
    }
    out
}

fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let c = limit(&a);
    assert_eq!(matches!(c, Cow::Owned(_)), a[0] > 9 || a[1] > 9);
    assert!(c[0] == a[0].min(9) && c[1] == a[1].min(9));
    let v = c.into_owned();
    assert!(v.len() == 2 && v[1] <= a[1]);
}
