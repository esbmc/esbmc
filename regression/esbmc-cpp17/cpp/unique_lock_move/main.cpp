#include <cassert>
#include <mutex>
#include <shared_mutex>
#include <utility>

std::mutex m;
std::shared_mutex r;

std::unique_lock<std::mutex> locked()
{
  std::unique_lock<std::mutex> lock(m);
  return lock;
}

int main()
{
  {
    std::unique_lock<std::mutex> a = locked();
    assert(a.owns_lock() && !m.try_lock());

    std::unique_lock<std::mutex> b;
    b = std::move(a);
    assert(b.owns_lock() && !a.owns_lock() && a.mutex() == nullptr);
    swap(a, b);
    assert(a.owns_lock() && !b.owns_lock());
  }
  assert(m.try_lock());
  m.unlock();

  {
    std::shared_lock<std::shared_mutex> a(r);
    std::shared_lock<std::shared_mutex> b(std::move(a));
    assert(b.owns_lock() && !a.owns_lock() && !r.try_lock());
  }
  assert(r.try_lock());
  r.unlock();
}
