use std::collections::HashMap;

fn total(values: &mut dyn Iterator<Item = u8>) -> u8 {
    values.next().unwrap_or(0) + values.next().unwrap_or(0)
}
fn main() {
    let m: HashMap<u8, u8> = [(1, 2), (3, 4)].into_iter().collect();
    assert!(total(&mut m.values().copied()) == 6);
    let mut owned: Box<dyn Iterator<Item = u8>> = Box::new(m.into_values());
    assert!(total(&mut *owned) == 6);
}
