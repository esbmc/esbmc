#[repr(align(8))]
struct Z;

fn main() {
    drop(unsafe { Box::from_raw(4usize as *mut Z) });
}
