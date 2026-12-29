fn main() {
    let v = vec![String::from("ab"), String::from("c")];
    let mut w = v.clone();
    w[0].remove(0);
    assert!(v[0] == "ab" && w[0] == "b" && w[1] == "c");
}
