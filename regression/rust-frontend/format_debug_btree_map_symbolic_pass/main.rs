use std::collections::BTreeMap;

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 10);
    let s = format!("{:?}", BTreeMap::from([(1u8, n)]));
    assert!(s.as_bytes()[4] == b'0' + n);
}
