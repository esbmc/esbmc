use std::mem::MaybeUninit;

const EMPTY: MaybeUninit<u32> = MaybeUninit::uninit();
const SEVEN: MaybeUninit<u32> = MaybeUninit::new(7);
const PADDED: MaybeUninit<(u8, u32)> = MaybeUninit::new((1, 2));
const ZEROED: MaybeUninit<(u8, u32)> = MaybeUninit::zeroed();
const MIXED: [MaybeUninit<u16>; 2] = [MaybeUninit::new(3), MaybeUninit::uninit()];

fn main() {
    let x = esbmc::any_u8();

    let mut a = EMPTY;
    a.write(x as u32);
    let mut b = SEVEN;
    unsafe {
        assert!(*a.as_ptr() == x as u32);
        assert!(*b.as_ptr() == 7);
        *b.as_mut_ptr() = 8;
        assert!(*SEVEN.as_ptr() == 7);
        assert!((*PADDED.as_ptr()).0 == 1 && (*PADDED.as_ptr()).1 == 2);
        assert!((*ZEROED.as_ptr()).1 == 0);
        assert!(*MIXED[0].as_ptr() == 3);
    }

    let mut buffer = [const { MaybeUninit::<u8>::uninit() }; 4];
    for i in 0..4 {
        buffer[i].write(x ^ i as u8);
    }
    assert!(unsafe { *buffer[3].as_ptr() } == x ^ 3);
}
