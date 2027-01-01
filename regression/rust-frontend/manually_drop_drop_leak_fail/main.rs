use std::mem::ManuallyDrop;

fn main() {
    let last = esbmc::any_u8();
    for i in 0..3 {
        let mut slot = ManuallyDrop::new(Box::new(i));
        if i <= last {
            unsafe { ManuallyDrop::drop(&mut slot) };
        }
    }
}
