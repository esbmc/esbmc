fn main() {
    let s = String::from("ab");
    // SAFETY: `text` is not used after `s` is dropped.
    let text: &'static str = unsafe { &*(s.as_str() as *const str) };
    println!("{} {} {}", 5, "constant", text);
    drop(s);
}
