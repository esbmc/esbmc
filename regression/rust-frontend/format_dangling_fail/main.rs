// std gives a text that starts with a placeholder no room in advance, so that this
// `push_str` moves it.
fn main() {
    let n = 5u32;
    let mut s = format!("{n}");
    let digit = s.as_ptr();
    s.push_str("abcdefgh");
    assert!(unsafe { *digit } == b'5');
}
