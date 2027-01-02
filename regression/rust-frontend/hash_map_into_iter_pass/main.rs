use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 10u8), (2, 20)]);
    for v in m.values_mut() {
        *v += 1;
    }
    assert!(m.into_iter().map(|(_, v)| v).sum::<u8>() == 32);
}
