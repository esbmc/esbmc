use std::collections::HashMap;

struct D(u8);
impl Drop for D {
    fn drop(&mut self) {
        assert!(self.0 != 2);
    }
}
fn main() {
    let mut m = HashMap::new();
    m.insert(1u8, D(2));
}
