extern "C" {
    fn inspect(x: &u32) -> bool;
}

fn main() {
    let f: unsafe extern "C" fn(&u32) -> bool = inspect;
    let x = Box::new(1u32);
    let y = unsafe { f(&x) };
    assert!(*x == 1 && (y || !y));
}
