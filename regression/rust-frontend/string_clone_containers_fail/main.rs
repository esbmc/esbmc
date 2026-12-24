fn main() {
    let v = vec![String::from("ab"), String::from("c")];
    let mut w = v.clone();
    w[0].remove(0);
    assert!(w[0].len() == v[0].len());
}
