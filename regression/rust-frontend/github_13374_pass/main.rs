struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {}
}

fn main() {
    let mut x = Count(1);
    let p = &raw mut x.0;
    unsafe { *p = 2 };
    assert!(x.0 == 2);
}
