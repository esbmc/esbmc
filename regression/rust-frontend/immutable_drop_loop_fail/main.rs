struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn main() {
    for i in 0..3u32 {
        let x = Count(i);
        let p = &raw const x.0 as *mut u32;
        if i == 2 {
            unsafe { *p = 7 };
        }
    }
}
