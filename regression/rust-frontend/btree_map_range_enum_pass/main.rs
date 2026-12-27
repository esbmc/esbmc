use std::collections::BTreeMap;

// rustc's size of `Value` is not the frontend's.
enum Value {
    Number(u32),
    Name(String),
}

fn main() {
    let mut m = BTreeMap::new();
    for k in 0..12u8 {
        m.insert(k, Err::<char, Value>(Value::Number(k.into())));
    }
    let mut r = m.range(5..7);
    assert!(matches!(r.next(), Some((5, Err(Value::Number(5))))));
    assert!(matches!(r.next(), Some((6, Err(Value::Number(6))))));
    assert!(r.next().is_none());
    assert!(!matches!(m[&0], Err(Value::Name(_))));
}
