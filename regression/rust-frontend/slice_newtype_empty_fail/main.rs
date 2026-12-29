fn main() {
    let a: [u8; 0] = [];
    let p = &a[..] as *const [u8];
    let w = unsafe { &*(p as *const W) };
    let _ = w.first();
}
#[repr(transparent)]
struct W {
    inner: [u8],
}
impl W {
    fn first(&self) -> u8 {
        self.inner[0]
    }
}
