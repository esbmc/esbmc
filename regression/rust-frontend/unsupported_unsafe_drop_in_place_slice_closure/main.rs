struct Unit;

impl Drop for Unit {
    fn drop(&mut self) {}
}

fn main() {
    let s: *mut [Unit] = std::ptr::slice_from_raw_parts_mut(std::ptr::null_mut(), 2);
    unsafe {
        let run = || std::ptr::drop_in_place(s);
        run()
    }
}
