// A mutable static that holds a trait object before the first write.
trait Level {
    fn get(&self) -> u8;
}
struct Fixed(u8);
struct Off;
impl Level for Fixed {
    fn get(&self) -> u8 {
        self.0
    }
}
impl Level for Off {
    fn get(&self) -> u8 {
        0
    }
}

static mut LEVEL: &(dyn Level + Sync) = &Fixed(7);
static mut CALL: &'static dyn Fn() -> u8 = &|| 3;

fn main() {
    let off = esbmc::any_bool();
    unsafe {
        assert!(CALL() == 3);
        assert!(LEVEL.get() == 7);
        if off {
            LEVEL = &Off;
        }
        assert!(LEVEL.get() == if off { 0 } else { 7 });
    }
}
