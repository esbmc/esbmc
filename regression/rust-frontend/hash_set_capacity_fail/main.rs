use std::collections::HashSet;

fn main() {
    let mut s = HashSet::from([1u16]);
    s.reserve(esbmc::any_usize());
}
