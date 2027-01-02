fn a() {}

fn main() {
    let x = esbmc::any_bool();
    let pointer = if x { a as *const () } else { std::ptr::null() };
    let f = unsafe { std::mem::transmute::<*const (), fn()>(pointer) };
    let _ = f;
}
