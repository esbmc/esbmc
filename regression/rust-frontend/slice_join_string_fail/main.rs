fn main() {
    let mut words = vec![String::from("ab")];
    if esbmc::any_bool() {
        words.push(String::from("c"));
    }
    assert!(words.join("/") == "ab/c");
}
