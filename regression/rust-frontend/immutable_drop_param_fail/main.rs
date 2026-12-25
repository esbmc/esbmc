struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn run(x: Count) -> u32 {
    let p = &raw const x.0 as *mut u32;
    unsafe { p.write(2) };
    x.0
}

fn main() {
    assert!(run(Count(1)) == 2);
}
