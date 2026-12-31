#include <assert.h>
#include <pthread.h>
#include <errno.h>
pthread_attr_t shared;

static void check(pthread_attr_t *a)
{
  static char stack[1 << 16];
  int i;
  size_t n;
  void *p;

  assert(pthread_attr_init(a) == 0);
  assert(pthread_attr_getdetachstate(a, &i) == 0);
  assert(i == PTHREAD_CREATE_JOINABLE);
  pthread_attr_getscope(a, &i);
  assert(i == PTHREAD_SCOPE_SYSTEM);
  pthread_attr_getinheritsched(a, &i);
  assert(i == PTHREAD_INHERIT_SCHED);

  assert(pthread_attr_setdetachstate(a, PTHREAD_CREATE_DETACHED) == 0);
  assert(pthread_attr_setdetachstate(a, 17) == EINVAL);
  assert(pthread_attr_setinheritsched(a, PTHREAD_EXPLICIT_SCHED) == 0);
  assert(pthread_attr_setguardsize(a, 8192) == 0);
  assert(pthread_attr_setstacksize(a, 1) == EINVAL);
  assert(pthread_attr_setstacksize(a, 1 << 20) == 0);

  pthread_attr_getdetachstate(a, &i);
  assert(i == PTHREAD_CREATE_DETACHED);
  pthread_attr_getinheritsched(a, &i);
  assert(i == PTHREAD_EXPLICIT_SCHED);
  pthread_attr_getguardsize(a, &n);
  assert(n == 8192);
  pthread_attr_getstacksize(a, &n);
  assert(n == 1 << 20);

  assert(pthread_attr_setstackaddr(a, stack + sizeof stack) == 0);
  assert(pthread_attr_setstacksize(a, sizeof stack) == 0);
  pthread_attr_getstackaddr(a, &p);
  assert(p == stack + sizeof stack);
  *((char *)p - 1) = 3;
  assert(stack[sizeof stack - 1] == 3);
  size_t half = sizeof stack / 2;
  assert(pthread_attr_setstack(a, stack, half) == 0);
  assert(pthread_attr_setstack(a, stack, 4) == EINVAL);
  pthread_attr_getstack(a, &p, &n);
  assert(p == stack && n == half);
  assert(pthread_attr_destroy(a) == 0);
}

int main(void)
{
  pthread_attr_t local;
  check(&local);
  check(&shared);
}
