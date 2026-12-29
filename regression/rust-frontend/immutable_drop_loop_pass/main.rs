struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn main() {
    for i in 0..3u32 {
        let x = Count(i);
        let p = &raw const x.0;
        assert!(unsafe { *p } == i);
    }
}
