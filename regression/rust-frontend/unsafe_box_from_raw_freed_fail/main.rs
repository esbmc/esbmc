fn main() {
    let p = Box::into_raw(Box::new(esbmc::any_u32()));
    drop(unsafe { Box::from_raw(p) });
    let b = unsafe { Box::from_raw(p) };
    std::mem::forget(b);
}
