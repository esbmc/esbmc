#include <assert.h>
#include <pthread.h>
int nondet_int(void);
struct s
{
  pthread_mutex_t m[2];
  int x;
};
void *t(void *arg)
{
  struct s l = {{PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER}, 0};
  int i = nondet_int();
  __ESBMC_assume(i == 0 || i == 1);
  pthread_mutex_lock(&l.m[i]);
  pthread_mutex_lock(&l.m[1 - i]);
  pthread_mutex_unlock(&l.m[0]);
  pthread_mutex_lock(&l.m[0]);
  assert(0);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  return 0;
}
