fn main() {
    let mut r = vec![String::from("ab"); 2];
    r[0].remove(0);
    assert!(r[0] == "b" && r[1] == "ab");
}
