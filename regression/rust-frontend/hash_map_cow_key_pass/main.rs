use std::borrow::Cow;
use std::collections::HashMap;

fn main() {
    let x = esbmc::any_u8();
    let mut map: HashMap<Cow<u8>, u8> = HashMap::new();
    map.insert(Cow::Borrowed(&7), 1);
    assert!(map.insert(Cow::Owned(7), x) == Some(1));
    assert!(map.len() == 1 && map.get(&7) == Some(&x));
    assert!(map.clone()[&7] == x);
}
