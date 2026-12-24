struct Counted(u8);
impl Clone for Counted {
    fn clone(&self) -> Self {
        Counted(self.0)
    }
    fn clone_from(&mut self, source: &Self) {
        self.0 = source.0 ^ 1;
    }
}
fn main() {
    let x = esbmc::any_u8();
    let a = vec![Counted(x), Counted(4)];
    let mut b = vec![Counted(9)];
    b.clone_from(&a);
    assert!(b.len() == 2);
    // The slots `b` had use `clone_from`, the rest `clone`.
    assert!(b[0].0 == x ^ 1 && b[1].0 == 4);
}
