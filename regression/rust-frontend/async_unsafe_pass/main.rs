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

async fn f(x: u8) -> u8 {
    let mut a = [x, 2];
    let p = a.as_mut_ptr();
    let y = Yield(false).await;
    unsafe { *p.add(1) = y };
    a[1]
}

fn main() {
    let mut f = Box::pin(f(esbmc::any_u8()));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(f.as_mut().poll(&mut cx).is_pending());
    assert!(f.as_mut().poll(&mut cx) == Poll::Ready(3));
}
