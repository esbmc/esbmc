extern "C" {
    fn inspect(x: &u32) -> bool;
}

fn main() {
    let f: unsafe extern "C" fn(&u32) -> bool = inspect;
    let p = Box::into_raw(Box::new(1u32));
    unsafe {
        drop(Box::from_raw(p));
        f(&*p);
    }
}
