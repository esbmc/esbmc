struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn run(depth: u32) {
    let x = Count(depth);
    if depth > 0 {
        run(depth - 1);
        let p = &raw const x.0 as *mut u32;
        unsafe { *p = 7 };
    }
}

fn main() {
    run(1);
}
