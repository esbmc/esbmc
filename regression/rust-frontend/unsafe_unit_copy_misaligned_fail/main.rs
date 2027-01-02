// A copy of zero-sized elements still needs aligned pointers.
struct Aligned(#[allow(dead_code)] [u32; 0]);

fn main() {
    let a = [0u32; 2];
    let mut b = Aligned([]);
    unsafe {
        let p = (a.as_ptr() as *const u8).add(1) as *const Aligned;
        std::ptr::copy_nonoverlapping(p, &raw mut b, 1);
    }
}
