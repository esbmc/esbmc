use std::collections::HashMap;

fn main() {
    let mut m = HashMap::new();
    m.insert(String::from("a"), vec![1u8]);
    m.entry(String::from("a")).or_default().push(2);
    assert!(m.get("a").unwrap().len() == 2);
    assert!(m.get("b").is_none());
}
