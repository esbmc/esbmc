fn main() {
    let s = String::from("ab");
    // SAFETY: wrong, `text` is used after `s` is dropped.
    let text: &'static str = unsafe { &*(s.as_str() as *const str) };
    drop(s);
    println!("{} {} {}", 5, "constant", text);
}
