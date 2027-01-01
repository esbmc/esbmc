#![feature(downcast_unchecked)]
use std::any::Any;

struct Metres(u16);
struct Feet(u16);

static mut DROPPED: u8 = 0;
impl Drop for Metres {
    fn drop(&mut self) {
        unsafe { DROPPED += 1 };
    }
}

fn main() {
    let x = esbmc::any_u16();
    let any: Box<dyn Any> = Box::new(Metres(x));
    assert!(unsafe { any.downcast_unchecked::<Metres>() }.0 == x);
    let sent: Box<dyn Any + Send> = Box::new(Metres(x));
    assert!(unsafe { sent.downcast_unchecked::<Metres>() }.0 == x);
    let shared: Box<dyn Any + Send + Sync> = Box::new(Metres(x));
    assert!(unsafe { shared.downcast_unchecked::<Metres>() }.0 == x);
    let _feet: Box<dyn Any> = Box::new(Feet(x));
    assert!(unsafe { DROPPED } == 3);
}
