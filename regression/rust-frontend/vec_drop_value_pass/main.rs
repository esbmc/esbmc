struct Add<'a>(&'a mut u32, u8);

impl Drop for Add<'_> {
    fn drop(&mut self) {
        *self.0 += self.1 as u32;
    }
}

fn main() {
    let a = esbmc::any_u8();
    let mut sum = 0;
    {
        let mut v = Vec::new();
        v.push(Add(&mut sum, a));
    }
    assert!(sum == a as u32);
}
