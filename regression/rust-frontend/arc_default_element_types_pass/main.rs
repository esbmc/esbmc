use std::sync::Arc;

struct Loud(#[allow(dead_code)] u32);

impl Drop for Loud {
    fn drop(&mut self) {
        panic!("no element is dropped");
    }
}

fn empty<T>(count: usize) {
    let a: Arc<[T]> = Arc::default();
    assert!(a.iter().next().is_none() && Arc::strong_count(&a) == count);
}

fn main() {
    empty::<Loud>(2);
    empty::<u128>(2);
    empty::<()>(2);
    let _s: Arc<str> = Arc::default();
    empty::<&str>(3);
    empty::<Box<u8>>(3);
}
