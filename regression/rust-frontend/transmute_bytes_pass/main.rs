#[derive(Clone, Copy)]
struct Pair {
    fst: u16,
    snd: u16,
}

fn main() {
    let x: u32 = 0x12345678;
    let le = x.to_le_bytes();
    let be = x.to_be_bytes();
    assert!(le[0] == 0x78 && le[3] == 0x12);
    assert!(be[0] == 0x12 && be[3] == 0x78);
    assert!(x.to_ne_bytes()[0] == 0x78);
    assert!(u32::from_le_bytes([0x78, 0x56, 0x34, 0x12]) == x);
    assert!(u32::from_be_bytes([0x12, 0x34, 0x56, 0x78]) == x);
    assert!(i32::from_le_bytes([0xFF; 4]) == -1);
    assert!(i16::from_be_bytes([0x80, 0x00]) == i16::MIN);
    assert!(u64::from_le_bytes([1, 0, 0, 0, 0, 0, 0, 0x80]) == 0x8000_0000_0000_0001);

    let n: u32 = unsafe { core::mem::transmute::<[u8; 4], u32>([0x78, 0x56, 0x34, 0x12]) };
    assert!(n == 0x12345678);
    let p: Pair = unsafe { core::mem::transmute::<[u8; 4], Pair>([1, 2, 3, 4]) };
    assert!(p.fst == 0x0201 && p.snd == 0x0403);
    let halves: [u16; 2] = unsafe { core::mem::transmute::<u32, [u16; 2]>(x) };
    assert!(halves[0] == 0x5678 && halves[1] == 0x1234);
    let t: (u8, u8) = unsafe { core::mem::transmute::<u16, (u8, u8)>(0xAABB) };
    assert!(t.0 == 0xBB && t.1 == 0xAA);
    let s: i8 = unsafe { core::mem::transmute::<u8, i8>(0x80) };
    assert!(s == -128);

    let v = esbmc::any_u32();
    assert!(u32::from_le_bytes(v.to_le_bytes()) == v);
    assert!(u32::from_be_bytes(v.to_le_bytes()) == v.swap_bytes());
    let w = esbmc::any_i16();
    assert!(i16::from_ne_bytes(w.to_ne_bytes()) == w);
    let q: Pair = unsafe { core::mem::transmute::<u32, Pair>(v) };
    assert!(q.fst as u32 == v & 0xFFFF && q.snd as u32 == v >> 16);
}
