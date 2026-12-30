use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

async fn get(b: Box<u32>) -> u32 {
    *b
}

// The finished future has dropped its box, so it is no value to move.
fn main() {
    let x = esbmc::any_u32();
    let mut future = Box::new(get(Box::new(x)));
    let mut cx = Context::from_waker(Waker::noop());
    let r = unsafe { Pin::new_unchecked(&mut *future) }.poll(&mut cx);
    assert!(matches!(r, Poll::Ready(v) if v == x));
    let _moved = *future;
}
