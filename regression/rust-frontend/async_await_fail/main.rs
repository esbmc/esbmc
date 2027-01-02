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

async fn add(x: u8) -> u8 {
    let y = x / 2;
    let z = Yield(false).await;
    y + z
}
async fn twice(x: u8) -> u8 {
    let r = &x;
    let a = add(*r).await;
    let b = add(a).await;
    *r / 4 + b
}

fn main() {
    let x = esbmc::any_u8();
    let mut f = Box::pin(twice(x));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(f.as_mut().poll(&mut cx).is_pending());
    assert!(f.as_mut().poll(&mut cx).is_pending());
    let b = (x / 2 + 3) / 2 + 3;
    assert!(f.as_mut().poll(&mut cx) == Poll::Ready(x / 4 + b - x / 255));
}
