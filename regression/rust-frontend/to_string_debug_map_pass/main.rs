use std::collections::BTreeMap;
use std::fmt;

struct M(BTreeMap<u8, u8>);
impl fmt::Display for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, f)
    }
}
fn main() {
    let s = M(BTreeMap::from([(1, 2)])).to_string();
    assert!(s == "{1: 2}");
}
