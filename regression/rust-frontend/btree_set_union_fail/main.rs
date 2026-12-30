use std::collections::BTreeSet;

fn count(x: u8) -> usize {
    BTreeSet::from([1u8]).union(&BTreeSet::from([x])).count()
}

fn main() {
    let n = if esbmc::any_bool() { count(1) } else { count(2) };
    assert!(n == 2);
}
