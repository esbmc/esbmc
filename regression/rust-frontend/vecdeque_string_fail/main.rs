use std::collections::VecDeque;

fn main() {
    let mut v = VecDeque::new();
    v.push_back(String::from("ab"));
    v.push_front(String::from("c"));
    assert!(v[1] == "c");
}
