// https://github.com/esbmc/esbmc/issues/13723
// In C++ a discarded lvalue is not read ([expr.context]p2), its use in + is.
#include <pthread.h>

int shared, other;

void *writer(void *)
{
  shared = 1;
  return nullptr;
}

int main()
{
  pthread_t thread;
  pthread_create(&thread, nullptr, writer, nullptr);
  (void)shared;
  (shared, other);
  pthread_join(thread, nullptr);
  return 0;
}
