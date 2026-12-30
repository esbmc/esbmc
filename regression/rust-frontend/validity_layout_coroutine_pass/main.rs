use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

async fn get(b: Box<u32>) -> u32 {
    *b
}

fn main() {
    let x = esbmc::any_u32();
    let future = Box::new(get(Box::new(x)));
    let mut future = *future;
    let mut cx = Context::from_waker(Waker::noop());
    let r = unsafe { Pin::new_unchecked(&mut future) }.poll(&mut cx);
    assert!(matches!(r, Poll::Ready(v) if v == x));
}
