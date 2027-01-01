extern "C" {
    fn f(x: &u32) -> u32;
}

fn main() {
    unsafe {
        let p = Box::into_raw(Box::new(1u32));
        let v = f(&*p);
        assert!(*p == 1);
        drop(Box::from_raw(p));
        assert!(v >= 1 || v == 0);
    }
}
