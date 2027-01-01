use std::marker::PhantomData;

extern "C" {
    fn keep<'a>(x: &'a mut u32, p: PhantomData<fn(&u8, &'static &'a ())>);
}

fn main() {
    let p = Box::into_raw(Box::new(1u32));
    unsafe { keep(&mut *p, PhantomData) };
}
