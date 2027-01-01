// The static is not lowered, as it holds a raw pointer constant, so the type
// that its other field coerces to `dyn` must not reach the dyn call in `main`.
trait Value: Sync {
    fn get(&self) -> u8;
}
impl Value for u8 {
    fn get(&self) -> u8 {
        *self
    }
}
struct Threaded;
impl Value for Threaded {
    fn get(&self) -> u8 {
        std::thread::spawn(|| 1).join().unwrap()
    }
}
struct Pair(#[allow(dead_code)] &'static dyn Value, #[allow(dead_code)] *const dyn Value);
unsafe impl Sync for Pair {}
#[allow(dead_code)]
static mut UNUSED: Pair = Pair(&Threaded, &3u8);

fn main() {
    let x = esbmc::any_u8();
    let value: &dyn Value = &x;
    assert!(value.get() == x);
}
