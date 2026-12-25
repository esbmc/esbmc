struct Count(u32);

impl Drop for Count {
    fn drop(&mut self) {
        self.0 += 1;
    }
}

fn main() {
    let pair = (Count(1), Count(2), 3u32);
    let p = &raw const pair.2;
    let first = pair.0;
    assert!(first.0 == 1);
    assert!(unsafe { *p } == 3);
}
