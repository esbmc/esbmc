#include <pthread.h>

int d[4];
int c = 1;

// Writes d[0] only, so the read of d[1] does not race.
static void *worker(void *)
{
  (c ? d[0] : d[1]) = 1;
  return nullptr;
}

int main()
{
  pthread_t t;
  pthread_create(&t, nullptr, worker, nullptr);
  int z = d[1];
  pthread_join(t, nullptr);
  return 0;
}
