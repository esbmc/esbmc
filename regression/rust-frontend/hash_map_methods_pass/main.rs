use std::collections::HashMap;

fn main() {
    let mut m: HashMap<u8, u16> = [(1, 10), (2, 20)].into_iter().collect();
    m.extend([(2, 22)]);
    m.extend(&HashMap::from([(1, 11)]));
    m.reserve(8);
    m.shrink_to_fit();
    assert!(m.get_key_value(&2) == Some((&2, &22)));
    assert!(m.len() == 2 && m.iter().len() == 2);
    assert!(m.into_keys().sum::<u8>() == 3);
}
