use std::fmt;

struct P(bool);
impl fmt::Debug for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value: &dyn fmt::Debug = if self.0 { &10u8 } else { &() };
        f.debug_tuple("P").field(value).field(value).finish()
    }
}
fn main() {
    let is_number = esbmc::any_bool();
    let text = format!("{:?}", P(is_number));
    if is_number {
        assert!(text == "P(10, 10)");
    } else {
        assert!(text == "P(10, 10)");
    }
}
