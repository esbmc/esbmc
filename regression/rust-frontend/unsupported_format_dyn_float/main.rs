use std::fmt::Display;

fn main() {
    let object: &dyn Display = &1.5f32;
    assert!(object.to_string() == "1.5");
}
