#[repr(transparent)]
struct Wrapper {
    inner: [u8],
}
impl Wrapper {
    fn new(b: &[u8]) -> &Wrapper {
        unsafe { &*(b as *const [u8] as *const Wrapper) }
    }
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn first(&self) -> u8 {
        self.inner[0]
    }
    fn tail(&self) -> &[u8] {
        &self.inner[1..]
    }
}
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let w = Wrapper::new(&a);
    assert!(w.len() == 3);
    assert!(w.first() == a[0]);
    assert!(w.tail().len() == 2 && w.tail()[1] == a[2]);
}
