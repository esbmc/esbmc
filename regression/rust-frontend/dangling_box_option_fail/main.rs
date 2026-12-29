fn main() {
    let mut o = Some(Box::new(1u32));
    std::mem::forget(o.take());
    let some = esbmc::any_bool();
    unsafe { *(&raw mut o as *mut usize) = if some { 8 } else { 0 } };
    let p = o;
    std::mem::forget(p);
}
