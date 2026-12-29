extern "C" {
    fn call(f: extern "C" fn());
}

static mut CALLS: u8 = 0;

extern "C" fn count() {
    unsafe { CALLS += 1 };
}

fn main() {
    unsafe {
        call(count);
        assert!(CALLS == 0);
    }
}
