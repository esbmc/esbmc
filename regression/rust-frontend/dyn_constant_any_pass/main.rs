// `downcast_ref`, `size_of_val` and `align_of_val` read the vtable of a constant.
use std::any::Any;

const VALUES: [&(dyn Any + Send + Sync); 3] = [&3u8, &"four", &5u32];

fn main() {
    let i = esbmc::any_u8() % 3;
    let value = VALUES[i as usize];
    let byte = value.downcast_ref::<u8>().copied();
    let text = value.downcast_ref::<&str>().map(|s| s.len());
    assert!(byte == (i == 0).then_some(3));
    assert!(text == (i == 1).then_some(4));
    assert!(value.is::<u32>() == (i == 2));
    assert!(size_of_val(value) == [1, 16, 4][i as usize]);
    assert!(align_of_val(value) == [1, 8, 4][i as usize]);
}
