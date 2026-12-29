extern "C" {
    fn f(x: &mut u32);
}

fn main() {
    unsafe {
        let p = Box::into_raw(Box::new(1u32));
        let r = &mut *p;
        drop(Box::from_raw(p));
        f(r);
    }
}
