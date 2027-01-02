use std::fmt;

struct M(bool);
impl fmt::Debug for M {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        map.entry(&1u8, &true).entries([(2u8, false)]);
        map.key(&()).value(&3u8);
        if self.0 {
            map.finish_non_exhaustive()
        } else {
            map.finish()
        }
    }
}
fn main() {
    let s = format!("{:#?}", M(true));
    assert!(s == "{\n    1: true,\n    2: false,\n    (): 3,\n    ..\n}");
}
