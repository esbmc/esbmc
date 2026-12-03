#include <pthread.h>

int nondet_int();
int y;

void f(int v)
{
  __ESBMC_assert(v != -5, "pos");
}

void *worker(void *dead)
{
  if (dead)
    __ESBMC_assume(y < 0);
  f(y);
  return NULL;
}

void *spawner(void *dead)
{
  pthread_t w;
  pthread_create(&w, NULL, worker, dead);
  return NULL;
}

int main()
{
  y = nondet_int();
  __ESBMC_assume(y > 0);
  pthread_t a, b;
  pthread_create(&a, NULL, spawner, NULL);
  pthread_create(&b, NULL, spawner, (void *)1);
}
