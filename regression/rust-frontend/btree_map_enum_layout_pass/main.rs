use std::collections::BTreeMap;

// rustc's size of `Key` is not the frontend's.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Number(u32),
    Name(String),
}

fn main() {
    let mut m = BTreeMap::new();
    m.insert(Key::Number(3), Err::<char, String>(String::from("x")));
    assert!(m.len() == 1);
    assert!(m.remove(&Key::Name(String::new())).is_none());
}
