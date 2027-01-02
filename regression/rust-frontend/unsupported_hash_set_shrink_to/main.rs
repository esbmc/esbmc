use std::collections::HashSet;

fn main() {
    let mut s = HashSet::from([1u8]);
    s.shrink_to(0);
}
