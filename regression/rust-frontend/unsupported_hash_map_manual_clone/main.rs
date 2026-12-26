use std::collections::HashMap;

struct Value(u8);
impl Clone for Value {
    fn clone(&self) -> Self {
        assert!(self.0 != esbmc::any_u8());
        Value(self.0)
    }
}
fn main() {
    let m = HashMap::from([(1u8, Value(1))]);
    assert!(m.clone().len() == 1);
}
