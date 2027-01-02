use std::fmt;

struct L(bool);
impl fmt::Debug for L {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 {
            f.debug_list().finish_non_exhaustive()?;
            f.debug_set().finish_non_exhaustive()
        } else {
            f.debug_list().finish()?;
            f.debug_set().finish()
        }
    }
}
fn main() {
    assert!(format!("{:?}", L(true)) == "[..]{..}");
    assert!(format!("{:#?}", L(true)) == "[..]{..}");
    let s = format!("{:#?}", L(false));
    assert!(s == "[\n]{\n}");
}
