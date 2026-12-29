use std::fmt;

struct Wide;
impl fmt::Debug for Wide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(f.width() == Some(4));
        assert!(f.alternate());
        f.pad("wide")
    }
}
fn main() {
    eprintln!("{:#8?}", Wide);
}
