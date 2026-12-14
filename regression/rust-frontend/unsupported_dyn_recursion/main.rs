trait Tr { fn m(&self, n: u32) -> u32; }
struct S;
impl Tr for S { fn m(&self, n: u32) -> u32 { n } }
impl<T: Tr + ?Sized> Tr for &T { fn m(&self, n: u32) -> u32 { (**self).m(n) } }
struct W<T>(T);
impl<T: Tr> Tr for W<T> {
    fn m(&self, n: u32) -> u32 {
        if n == 0 { return self.0.m(0); }
        let w = W(self);
        let d: &dyn Tr = &w;
        d.m(n - 1)
    }
}
fn main() { let d: &dyn Tr = &W(S); assert!(d.m(3) == 0); }
