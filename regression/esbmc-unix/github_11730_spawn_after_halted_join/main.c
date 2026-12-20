#include <pthread.h>
#include <stdlib.h>
extern void __VERIFIER_atomic_begin(void);
extern void __VERIFIER_atomic_end(void);
char *v;
void *safe_malloc(size_t n)
{
  void *p = malloc(n);
  if (!p)
    abort();
  return p;
}
void *thread1(void *a)
{
  v = safe_malloc(1);
  return 0;
}
void *thread2(void *a)
{
  __VERIFIER_atomic_begin();
  v[0] = 'X';
  __VERIFIER_atomic_end();
  return 0;
}
void *thread0(void *a)
{
  pthread_t t1, t2, t3;
  pthread_create(&t1, 0, thread1, 0);
  pthread_join(t1, 0);
  pthread_create(&t2, 0, thread2, 0);
  pthread_create(&t3, 0, thread2, 0);
  pthread_join(t2, 0);
  pthread_join(t3, 0);
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, thread0, 0);
  pthread_join(t, 0);
  return 0;
}
