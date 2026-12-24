// The address decides whether an element of a [u8; 8] is aligned for a u32, also
// when the pointer may point into a [u32; 2] instead (esbmc#13032).
fn main() {
    let a: [u8; 8] = [1; 8];
    let b: [u32; 2] = [0x01010101; 2];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let p = if esbmc::any_bool() {
        unsafe { (&raw const a as *const u8).add(i) as *const u32 }
    } else {
        unsafe { (&raw const b as *const u8).add(i) as *const u32 }
    };
    if p as usize % 4 == 0 {
        assert!(unsafe { p.read() } == 0x01010101);
    }
}
