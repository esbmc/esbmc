struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn main() {
    let x = Count(1);
    let read = move || {
        let p = &raw const x;
        unsafe { (*p).0 }
    };
    assert!(read() == 1);
}
