struct Mod4(u8);
impl PartialEq for Mod4 {
    fn eq(&self, other: &Self) -> bool {
        self.0 % 4 == other.0 % 4
    }
    fn ne(&self, other: &Self) -> bool {
        self.0 % 8 != other.0 % 8
    }
}
fn main() {
    let x = esbmc::any_u8();
    let (a, b) = (Box::new(Mod4(x)), Box::new(Mod4(x ^ 4)));
    assert!(a == b);
    assert!(a != b);
}
