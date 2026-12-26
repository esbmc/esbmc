fn main() {
    let i = usize::from(esbmc::any_u8() % 4);
    let b = String::from("h\u{e9}!").into_boxed_str();
    assert!(b.len() == 4 && b.chars().count() == 3);
    let bytes = b.into_string().into_boxed_str().into_boxed_bytes();
    assert!(bytes[0] == b'h' && bytes[2] == 0xa9);
    assert!(bytes[i] != b'!');
}
