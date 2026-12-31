// The tag of a `Box<dyn Send>`, which has no methods, selects the destructor.
static mut SUM: u8 = 0;

struct One;
struct Many(u8);

impl Drop for One {
    fn drop(&mut self) {
        unsafe { SUM += 1 };
    }
}
impl Drop for Many {
    fn drop(&mut self) {
        unsafe { SUM += self.0 };
    }
}

fn main() {
    let one = esbmc::any_bool();
    let held: Box<dyn Send> = if one { Box::new(One) } else { Box::new(Many(10)) };
    drop(held);
    let sum = unsafe { SUM };
    assert!(sum == if one { 1 } else { 10 });
}
