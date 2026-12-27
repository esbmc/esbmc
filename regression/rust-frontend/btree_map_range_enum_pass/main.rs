use std::collections::BTreeMap;

fn main() {
    let x = esbmc::any_bool();
    // rustc's size of an `Option<bool>` is not the frontend's.
    let mut m = BTreeMap::new();
    for k in 0..12u8 {
        m.insert(k, Some(x));
    }
    m.insert(6, None);
    let mut r = m.range(5..7);
    assert!(r.next() == Some((&5, &Some(x))));
    assert!(r.next() == Some((&6, &None)));
    assert!(r.next().is_none());
}
