// The `String` grows with each piece: `"`, the letters, `\n` and `"`. Byte by byte its
// capacity would be 32.
fn main() {
    let text = format!("{:?}", "abcdefghijklmnopqrst\n");
    assert!(text.len() == 24 && text.capacity() == 42);
}
