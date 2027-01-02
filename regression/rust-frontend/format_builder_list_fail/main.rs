use std::fmt;

struct L(bool);
impl fmt::Debug for L {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        list.entry(&1u8).entries([true, false].iter()).entry(&());
        if self.0 {
            list.finish_non_exhaustive()
        } else {
            list.finish()
        }
    }
}
fn main() {
    assert!(format!("{:?}", L(true)) == "[1, true, false, (), ..]");
    let s = format!("{:?}", L(false));
    assert!(s == "{1, true, false, ()}");
}
