use std::fmt;

struct Hex(u8);
impl fmt::Debug for Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Hex").field(&format_args!("{:x}", self.0)).finish()
    }
}
fn main() {
    assert!(format!("{:?}", Hex(255)) == "Hex(ff)");
}
