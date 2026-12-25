struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn main() {
    let x = Count(1);
    let p = &raw const x.0 as *mut u32;
    if esbmc::any_bool() {
        drop(x);
    } else {
        unsafe { *p = 2 };
    }
}
