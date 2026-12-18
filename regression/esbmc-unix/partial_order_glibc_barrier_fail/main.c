typedef unsigned long pthread_t;
typedef union { char __size[32]; long int __align; } pthread_barrier_t;
typedef union { char __size[4]; int __align; } pthread_barrierattr_t;
extern int pthread_create(pthread_t *, const void *, void *(*)(void *), void *);
extern int pthread_join(pthread_t, void **);
extern int pthread_barrier_init(pthread_barrier_t *, const pthread_barrierattr_t *, unsigned);
extern int pthread_barrier_wait(pthread_barrier_t *);
int data;
pthread_barrier_t b;
void *t(void *a)
{
  pthread_barrier_wait(&b);
  data = 1;
  return 0;
}
int main()
{
  pthread_t a;
  pthread_barrier_init(&b, 0, 2);
  pthread_create(&a, 0, t, 0);
  pthread_barrier_wait(&b);
  __ESBMC_assert(data == 1, "barrier orders");
  pthread_join(a, 0);
  return 0;
}
