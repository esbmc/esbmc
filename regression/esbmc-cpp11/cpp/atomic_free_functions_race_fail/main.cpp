#include <atomic>
#include <cassert>
#include <pthread.h>

std::atomic<int> n(0);

// Each access is atomic, but another thread can run between the two.
void *add(void *)
{
  int old = std::atomic_load(&n);
  std::atomic_store(&n, old + 1);
  return nullptr;
}

int main()
{
  pthread_t a, b;
  pthread_create(&a, nullptr, add, nullptr);
  pthread_create(&b, nullptr, add, nullptr);
  pthread_join(a, nullptr);
  pthread_join(b, nullptr);
  assert(std::atomic_load(&n) == 2);
}
