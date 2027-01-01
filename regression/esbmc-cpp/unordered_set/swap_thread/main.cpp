#include <cassert>
#include <pthread.h>
#include <unordered_set>

// Nothing is shared, so the model must not report a race of its own.
void *worker(void *)
{
  std::unordered_set<int> c, d;
  c.insert(1);
  auto it = c.begin();
  c.swap(d);
  assert(*it == 1);
  return nullptr;
}

int main()
{
  pthread_t a, b;
  pthread_create(&a, nullptr, worker, nullptr);
  pthread_create(&b, nullptr, worker, nullptr);
  pthread_join(a, nullptr);
  pthread_join(b, nullptr);
}
