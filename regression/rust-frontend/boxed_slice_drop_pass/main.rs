struct Noisy(u8);

static mut DROPPED: u8 = 0;

impl Drop for Noisy {
    fn drop(&mut self) {
        unsafe { DROPPED += self.0 };
    }
}

fn dropped() -> u8 {
    unsafe { DROPPED }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 100);
    let b = vec![Noisy(x), Noisy(2)].into_boxed_slice();
    assert!(dropped() == 0);
    drop(b);
    assert!(dropped() == x + 2);
}
