// github issue 11305: sem_getvalue returned a nondet value
#include <pthread.h>
#include <semaphore.h>
#include <stddef.h>

sem_t sem;

int main(void)
{
  int v = -1;
  sem_init(&sem, 0, 2);
  sem_getvalue(&sem, &v);
  __ESBMC_assert(v == 2, "init");
  sem_post(&sem);
  sem_getvalue(&sem, &v);
  __ESBMC_assert(v == 3, "post");
  sem_wait(&sem);
  sem_trywait(&sem);
  sem_getvalue(&sem, &v);
  __ESBMC_assert(v == 1, "wait");
  sem_wait(&sem);
  sem_getvalue(&sem, &v);
  __ESBMC_assert(v == 0, "empty");
  sem_destroy(&sem);
  return 0;
}
