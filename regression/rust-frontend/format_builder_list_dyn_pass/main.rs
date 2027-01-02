use std::fmt;

struct L(bool);
impl fmt::Debug for L {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entry: &dyn fmt::Debug = if self.0 { &1u8 } else { &true };
        f.debug_list().entry(entry).finish()
    }
}
fn main() {
    assert!(format!("{:?}", L(true)) == "[1]");
    let text = format!("{:?}", L(false));
    assert!(text == "[true]");
}
