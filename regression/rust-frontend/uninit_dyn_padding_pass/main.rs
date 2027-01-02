trait Sum {
    fn sum(&self) -> u32;
}
#[repr(C)]
struct S {
    a: u32,
    b: u8,
    c: u32,
}
impl Sum for S {
    fn sum(&self) -> u32 {
        self.a + self.b as u32 + self.c
    }
}

fn main() {
    let s: Box<dyn Sum> = Box::new(S { a: 1, b: 2, c: 3 });
    let p = &raw const *s as *const u8;
    let x = unsafe { *p.add(8) };
    assert!(x == 3);
    assert!(s.sum() == 6);
}
