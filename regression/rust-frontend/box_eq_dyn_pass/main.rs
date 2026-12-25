trait Id {
    fn id(&self) -> u8;
}
struct A(u8);
struct B;
impl Id for A {
    fn id(&self) -> u8 {
        self.0
    }
}
impl Id for B {
    fn id(&self) -> u8 {
        9
    }
}
impl PartialEq for dyn Id {
    fn eq(&self, other: &dyn Id) -> bool {
        self.id() == other.id()
    }
}
fn main() {
    let x = esbmc::any_u8();
    let (a, b): (Box<dyn Id>, Box<dyn Id>) = (Box::new(A(x)), Box::new(B));
    assert!((*a == *b) == (x == 9));
    assert!(PartialEq::eq(&a, &b) == (x == 9));
}
