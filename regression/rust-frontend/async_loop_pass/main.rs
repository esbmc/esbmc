use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

// Pending once, then ready.
struct Yield(bool);
impl Future for Yield {
    type Output = u8;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u8> {
        if self.0 {
            return Poll::Ready(3);
        }
        self.0 = true;
        Poll::Pending
    }
}

async fn sum(values: [u8; 3]) -> u32 {
    let mut total = 0;
    for v in values {
        total += u32::from(v) + u32::from(Yield(false).await);
    }
    total
}

fn main() {
    let v = [esbmc::any_u8(), esbmc::any_u8(), 1];
    let mut f = Box::pin(sum(v));
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..3 {
        assert!(f.as_mut().poll(&mut cx).is_pending());
    }
    let total = u32::from(v[0]) + u32::from(v[1]) + 10;
    assert!(f.as_mut().poll(&mut cx) == Poll::Ready(total));
}
