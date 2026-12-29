struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {}
}

fn main() {
    let x = Count(1);
    let p = &raw const x.0 as *mut u32;
    unsafe { *p = 2 };
    assert!(x.0 == 2);
}
