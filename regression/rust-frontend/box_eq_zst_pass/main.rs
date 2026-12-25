struct Never;
impl PartialEq for Never {
    fn eq(&self, _: &Self) -> bool {
        false
    }
}
fn main() {
    let a = Box::new(Never);
    assert!(a != a);
    assert!(Box::new(()) == Box::new(()));
}
