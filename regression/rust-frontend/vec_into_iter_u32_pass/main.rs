// A 4-byte element: `next` advances the pointer by the element size, so the
// second element is the second `u32`, not the second byte.
fn main() {
    let mut v: Vec<u32> = Vec::new();
    v.push(0x01020304);
    v.push(0x05060708);
    let mut it = v.into_iter();
    assert!(it.next() == Some(0x01020304));
    assert!(it.next() == Some(0x05060708));
    assert!(it.next().is_none());
}
