use std::mem::transmute;

#[repr(i16)]
enum Level {
    Low = -300,
    Zero = 0,
    High = 300,
}

fn main() {
    // 300 is 0x012C, so its little-endian bytes are 0x2C, 0x01.
    let level = unsafe { transmute::<[u8; 2], Level>([0x01, 0x2C]) };
    assert!(level as i16 == 300);
}
