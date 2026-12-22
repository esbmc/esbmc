// A `Box<dyn Send>` in a `Box<dyn Send>`: the inner value is dropped once.
static mut DROPS: u8 = 0;

struct Token(u8);

impl Drop for Token {
    fn drop(&mut self) {
        unsafe { DROPS += self.0 };
    }
}

fn main() {
    let v = esbmc::any_u8();
    {
        let inner: Box<dyn Send> = Box::new(Token(v));
        let middle: Box<dyn Send> = Box::new(inner);
        let _outer: Box<dyn Send> = Box::new(middle);
    }
    let drops = unsafe { DROPS };
    assert!(drops == 0, "dropped");
}
