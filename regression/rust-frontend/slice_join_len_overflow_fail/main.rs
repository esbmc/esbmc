use std::borrow::Borrow;

struct Empty;
impl Borrow<str> for Empty {
    fn borrow(&self) -> &str {
        ""
    }
}

fn main() {
    let parts = [const { Empty }; usize::MAX];
    parts.join("ab");
}
