use std::fmt::{self, Display};

struct Celsius(u8);
impl Display for Celsius {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if f.sign_plus() {
            f.write_str("+7C")
        } else {
            f.write_str("7C")
        }
    }
}
// The type behind the object, and so the impl, depends on the input.
fn main() {
    let degrees = Celsius(7);
    let is_degrees = esbmc::any_bool();
    let object: &dyn Display = if is_degrees { &degrees } else { &42u8 };
    let text = object.to_string();
    if is_degrees {
        assert!(text == "7C" && degrees.0 == 7);
    } else {
        assert!(text == "42");
    }
    let object: &dyn Display = &degrees;
    assert!(format!("<{object:+}>") == "<+7C>");
}
