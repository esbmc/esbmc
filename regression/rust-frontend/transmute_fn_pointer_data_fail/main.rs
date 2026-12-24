fn main() {
    let x = 7u32;
    let pointer = &x as *const u32 as *const ();
    let f = unsafe { std::mem::transmute::<*const (), fn()>(pointer) };
    f();
}
