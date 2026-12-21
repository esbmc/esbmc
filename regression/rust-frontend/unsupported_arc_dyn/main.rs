use std::sync::Arc;

trait T {
    fn f(&self) -> u8;
}
struct S;
impl T for S {
    fn f(&self) -> u8 {
        1
    }
}

fn main() {
    let a: Arc<dyn T> = Arc::new(S);
    assert!(a.f() == 1);
}
