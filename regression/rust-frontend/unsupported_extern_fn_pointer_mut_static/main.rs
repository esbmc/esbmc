extern "C" {
    fn keep(p: &'static mut u32);
}

fn main() {
    let f: unsafe extern "C" fn(&'static mut u32) = keep;
    unsafe { f(Box::leak(Box::new(1))) };
}
