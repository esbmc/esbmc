use std::borrow::Cow;

fn main() {
    let x = esbmc::any_u8();
    let owned: fn(Vec<u8>) -> Cow<'static, [u8]> = Cow::Owned;
    let mut cow = owned(vec![x, 2]);
    assert!(matches!(cow, Cow::Owned(_)));
    assert!(cow[0] == x && cow.len() == 2);
    cow.to_mut()[0] = 7;
    assert!(cow[0] == 7);
    let borrowed: fn(&'static [u8]) -> Cow<'static, [u8]> = Cow::Borrowed;
    assert!(matches!(borrowed(&[4, 5]), Cow::Borrowed([4, 5])));
    let text = Some("ab").map(Cow::<str>::Borrowed).unwrap();
    assert!(text.len() == 2);
}
