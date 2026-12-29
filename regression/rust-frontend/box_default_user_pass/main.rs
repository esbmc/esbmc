// The value comes from the user's `Default`, not a zeroed allocation.
struct Seven(u32);
impl Default for Seven {
    fn default() -> Self {
        Seven(7)
    }
}
fn main() {
    let b: Box<Seven> = Box::default();
    assert!(b.0 == 7);
}
