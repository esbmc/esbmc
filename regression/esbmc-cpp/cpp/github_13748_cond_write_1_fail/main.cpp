#include <pthread.h>

int d[4];
int c = 1;
int i = 0;

// Both arms name d[0], so the one not taken must not hide the write.
static void *worker(void *)
{
  (c ? d[0] : d[i]) = 1;
  return nullptr;
}

int main()
{
  pthread_t t;
  pthread_create(&t, nullptr, worker, nullptr);
  int z = d[0];
  pthread_join(t, nullptr);
  return 0;
}
