use std::fmt;

struct P(u8);
impl fmt::Debug for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value: &dyn fmt::Debug = &self.0;
        f.debug_tuple("P").field(value).field(value).finish()
    }
}
fn main() {
    assert!(format!("{:?}", P(1)) == "P(1, 1)");
}
