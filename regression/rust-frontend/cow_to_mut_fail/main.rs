use std::borrow::Cow;

fn main() {
    let a = [esbmc::any_u8(), 2];
    let mut c = Cow::Borrowed(&a[..]);
    c.to_mut()[0] = 5;
    assert!(c[0] == 5);
    assert!(a[0] == 5);
}
