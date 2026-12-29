use std::ptr::NonNull;

fn main() {
    let p: NonNull<u32>;
    {
        let mut x = esbmc::any_u32();
        p = NonNull::from(&mut x);
    }
    let _r: &u32 = unsafe { p.as_ref() };
}
