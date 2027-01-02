use std::mem::transmute;

fn main() {
    let low = esbmc::any_u8();
    // 0xD800 to 0xDFFF are surrogates, which are no `char`.
    let c = unsafe { transmute::<[u8; 4], char>([low, 0xD8, 0, 0]) };
    assert!(c as u32 >= 0xD800);
}
