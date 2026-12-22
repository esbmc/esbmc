use std::any::Any;

fn main() {
    let v = esbmc::any_u8();
    let a: &dyn Any = &v;
    assert!(a.downcast_ref::<i8>().is_none());
}
