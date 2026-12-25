struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn main() {
    let x = Count(1);
    let read = move || {
        let p = &raw const x.0 as *mut u32;
        unsafe { *p = 2 };
        x.0
    };
    assert!(read() == 2);
}
