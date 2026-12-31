use std::collections::BTreeMap;

fn main() {
    let mut m: BTreeMap<String, u32> = BTreeMap::new();
    *m.entry(String::from("b")).or_default() += 1;
    assert!(m.get("b") == Some(&1) && m.get("a").is_none());
}
