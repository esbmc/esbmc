#[repr(transparent)]
struct W(*const u8);

fn main() {
    let x = [1u8, 2, 3, 4];
    let y = [5u8, 6];
    let mut p: *const u8 = &raw const x as *const u8;
    unsafe { (&raw mut p as *mut W).write(W(&raw const y as *const u8)) };
    let i = esbmc::any_u8() as usize;
    esbmc::assume(i <= 2);
    let _v = unsafe { *p.wrapping_add(i) };
}
