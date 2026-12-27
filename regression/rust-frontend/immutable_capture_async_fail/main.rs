use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

fn main() {
    let x = 5u32;
    let mut f = pin!(async move {
        let p = &raw const x as *mut u32;
        unsafe { *p = 7 };
        x
    });
    let mut cx = Context::from_waker(Waker::noop());
    assert!(f.as_mut().poll(&mut cx) == Poll::Ready(7));
}
