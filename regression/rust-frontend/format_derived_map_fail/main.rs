use std::collections::BTreeMap;

#[derive(Debug)]
#[allow(dead_code)]
struct S {
    m: BTreeMap<u8, u8>,
    end: bool,
}
fn main() {
    let m = BTreeMap::from([(1, 2)]);
    let s = format!("{:?}", S { m, end: true });
    assert!(s == "S { m: [(1, 2)], end: true }");
}
