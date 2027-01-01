use std::borrow::Cow;

fn main() {
    let x = esbmc::any_u8();
    let owned: fn(Vec<u8>) -> Cow<'static, [u8]> = Cow::Owned;
    match owned(vec![x]) {
        Cow::Borrowed(_) => {}
        Cow::Owned(v) => assert!(v[0] != x),
    }
}
