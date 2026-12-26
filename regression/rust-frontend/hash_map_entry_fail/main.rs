use std::collections::HashMap;

fn main() {
    let mut counts: HashMap<u8, u32> = HashMap::new();
    let k = esbmc::any_u8();
    *counts.entry(k).or_insert(0) += 1;
    *counts.entry(3).or_default() += 1;
    assert!(counts[&k] == 1);
}
