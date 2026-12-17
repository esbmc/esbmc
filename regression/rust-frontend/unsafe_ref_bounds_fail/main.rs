fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = a.as_ptr();
    let _r: &u32 = unsafe { &*p.add(4) };
}
