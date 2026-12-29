use std::marker::PhantomData;

extern "C" {
    fn keep<'a>(x: &'a mut u32, p: PhantomData<&'static &'a ()>);
    fn later();
}

fn main() {
    let p = Box::into_raw(Box::new(1u32));
    unsafe {
        keep(&mut *p, PhantomData);
        let v = *p;
        later();
        assert!(*p == v);
    }
}
