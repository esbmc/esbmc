fn main() {
    let mut s = String::from("ab");
    let mut short = String::from("x");
    short.clone_from(&s);
    let mut long = String::from("wxyz");
    long.clone_from(&s);
    s.remove(0);
    assert!(short == "ab" && long == "ab" && s == "b");
}
