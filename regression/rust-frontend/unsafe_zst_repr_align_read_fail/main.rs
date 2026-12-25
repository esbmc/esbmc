// The alignment of a zero-sized struct is that of its `repr(align)`.
#[repr(align(4))]
struct Aligned;

fn main() {
    let a = [0u32; 2];
    let p = unsafe { a.as_ptr().byte_add(2) } as *const Aligned;
    let _ = unsafe { p.read() };
}
