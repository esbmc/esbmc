// Rust leaves open whether two functions have different addresses.
fn a() {}

fn b() {}

trait Object {
    fn id(&self) -> u8 {
        1
    }
}

impl Object for fn() {}

fn main() {
    let (f, g): (fn(), fn()) = (a, b);
    let (x, y): (&dyn Object, &dyn Object) = (&f, &g);
    assert!(x.id() == y.id());
    let first = unsafe { *(x as *const dyn Object as *const usize) };
    let second = unsafe { *(y as *const dyn Object as *const usize) };
    assert!(first != second);
}
