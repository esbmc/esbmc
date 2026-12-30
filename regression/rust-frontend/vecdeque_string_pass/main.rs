use std::collections::VecDeque;

fn main() {
    let mut v = VecDeque::new();
    v.push_back(String::from("ab"));
    v.push_front(String::from("c"));
    for s in v.iter_mut() {
        s.push('x');
    }
    assert!(v[0] == "cx" && v[1] == "abx");
    assert!(v.pop_back().unwrap().len() == 3);
}
