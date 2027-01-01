extern "C" {
    fn call(f: usize);
}

static mut CALLS: u8 = 0;

extern "C" fn count() {
    unsafe { CALLS += 1 };
}

fn main() {
    unsafe {
        call(count as *const () as usize);
        assert!(CALLS == 0);
    }
}
