fn main() {
    let mut words = vec![String::from("ab")];
    if esbmc::any_bool() {
        words.push(String::from("c"));
    }
    let s = words.join("/");
    assert!(s == if words.len() == 2 { "ab/c" } else { "ab" });
    assert!(words[0] == "ab");
}
