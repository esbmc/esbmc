extern "C" {
    fn keep(x: &'static mut u32);
}

fn main() {
    let x = Box::leak(Box::new(1));
    unsafe { keep(x) };
}
