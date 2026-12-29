struct Next(u8);
impl PartialEq for Next {
    fn eq(&self, other: &Self) -> bool {
        self.0 + 1 == other.0
    }
}
fn main() {
    let a = Box::new(Next(esbmc::any_u8()));
    let _ = a == Box::new(Next(7));
}
