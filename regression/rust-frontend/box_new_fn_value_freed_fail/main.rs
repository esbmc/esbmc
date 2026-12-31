// The allocation ends with the box.
fn main() {
    let f: fn(u8) -> Box<u8> = Box::new;
    let b = f(esbmc::any_u8());
    let p: *const u8 = &*b;
    drop(b);
    let _value = unsafe { *p };
}
