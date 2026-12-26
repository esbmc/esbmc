use std::collections::HashMap;

fn main() {
    let mut m: HashMap<u8, u8> = HashMap::new();
    m.insert(1, 2);
    assert!(m.len() != 1);
}
