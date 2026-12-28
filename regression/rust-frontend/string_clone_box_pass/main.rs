fn main() {
    let o = Some(Box::new(String::from("ab")));
    let p = o.clone();
    drop(o);
    assert!(*p.unwrap() == "ab");
}
