extern "C" {
    fn f(x: &u32) -> u32;
}

fn main() {
    unsafe {
        let p = Box::into_raw(Box::new(1u32));
        let r = &*p;
        drop(Box::from_raw(p));
        f(r);
    }
}
