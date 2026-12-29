use std::collections::HashMap;

fn main() {
    let mut maps: Vec<HashMap<u8, Option<Box<u8>>>> = Vec::new();
    maps.push(HashMap::from([(1, Some(Box::new(2)))]));
    assert!(maps[0][&1].as_deref() == Some(&2));
    let last = maps.pop().unwrap();
    assert!(last.len() == 1 && maps.is_empty());
}
