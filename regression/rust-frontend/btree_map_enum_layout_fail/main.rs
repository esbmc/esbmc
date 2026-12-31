use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::new();
    m.insert(1u8, Err::<char, String>(String::from("x")));
    assert!(m[&1].is_ok());
}
