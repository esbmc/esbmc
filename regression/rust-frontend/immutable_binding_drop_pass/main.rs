struct Count {
    left: u32,
}

impl Drop for Count {
    fn drop(&mut self) {
        let p = &raw mut self.left;
        unsafe { *p -= 1 };
        assert!(self.left == 1);
    }
}

fn main() {
    let c = Count { left: 2 };
    assert!(unsafe { (&raw const c.left).read() } == 2);
    let v = vec![1u8, 2];
    assert!(v[1] == 2);
}
