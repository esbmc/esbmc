use std::collections::HashMap;

fn main() {
    assert!(format!("{:?}", HashMap::<u8, u8>::new()) == "{}");
    let s = format!("{:?}", HashMap::from([(1u8, true)]));
    assert!(s == "[(1, true)]");
}
