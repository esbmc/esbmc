struct Count(u32, *mut u32);

impl Drop for Count {
    fn drop(&mut self) {
        if !self.1.is_null() {
            unsafe { *self.1 = 7 };
        }
    }
}

fn run(depth: u32, outer: *mut u32) {
    let x = Count(depth, outer);
    if depth > 0 {
        run(depth - 1, &raw const x.0 as *mut u32);
    }
}

fn main() {
    run(1, core::ptr::null_mut());
}
