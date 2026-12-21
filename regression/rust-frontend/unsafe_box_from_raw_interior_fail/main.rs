fn main() {
    let a = Box::new([esbmc::any_u32(), 1]);
    let p = Box::into_raw(a) as *mut u32;
    let b = unsafe { Box::from_raw(p.add(1)) };
    std::mem::forget(b);
}
