fn main() {
    let texts: Vec<String> = [-1i32, 20].iter().map(ToString::to_string).collect();
    assert!(texts[0] == "-1" && texts[1] == "20");
}
