fn main() {
    let words = [String::from("ab"), String::from("c")];
    let s = if esbmc::any_bool() {
        words.join("/")
    } else {
        words[1..].join("/")
    };
    assert!(s.len() == 4);
}
