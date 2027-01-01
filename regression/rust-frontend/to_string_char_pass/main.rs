fn main() {
    let c = esbmc::any_char();
    let text = c.to_string();
    assert!(text.len() == c.len_utf8());
    assert!(text.chars().next() == Some(c));
}
