use std::collections::HashMap;

fn main() {
    let mut map = HashMap::from([(1u8, 2u8)]);
    assert!(format!("{:?}", map.drain()) == "[(1, 2)]");
}
