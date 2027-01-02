typedef unsigned long pthread_t;
typedef union { char __size[40]; long int __align; } pthread_mutex_t;
typedef union { char __size[48]; long long int __align; } pthread_cond_t;
extern int pthread_create(pthread_t *, const void *, void *(*)(void *), void *);
extern int pthread_join(pthread_t, void **);
extern int pthread_mutex_init(pthread_mutex_t *, const void *);
extern int pthread_mutex_lock(pthread_mutex_t *);
extern int pthread_mutex_unlock(pthread_mutex_t *);
extern int pthread_cond_init(pthread_cond_t *, const void *);
extern int pthread_cond_wait(pthread_cond_t *, pthread_mutex_t *);
extern int pthread_cond_signal(pthread_cond_t *);
typedef struct
{
  pthread_mutex_t m;
  pthread_cond_t ready;
  int done;
} gate_t;
void *t(void *a)
{
  gate_t *g = a;
  pthread_mutex_lock(&g->m);
  g->done = 1;
  pthread_cond_signal(&g->ready);
  pthread_mutex_unlock(&g->m);
  return 0;
}
int main()
{
  gate_t g;
  g.done = 0;
  pthread_mutex_init(&g.m, 0);
  pthread_cond_init(&g.ready, 0);
  pthread_t a;
  pthread_create(&a, 0, t, &g);
  pthread_mutex_lock(&g.m);
  while (!g.done)
    pthread_cond_wait(&g.ready, &g.m);
  pthread_mutex_unlock(&g.m);
  __ESBMC_assert(g.done == 0, "the wait ends before the signal");
  pthread_join(a, 0);
  return 0;
}
