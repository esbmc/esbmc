typedef unsigned long pthread_t;
typedef union { char __size[16]; long int __align; } sem_t;
extern int pthread_create(pthread_t *, const void *, void *(*)(void *), void *);
extern int pthread_join(pthread_t, void **);
extern int sem_init(sem_t *, int, unsigned int);
extern int sem_wait(sem_t *);
extern int sem_post(sem_t *);
int data;
sem_t s;
void *t(void *a)
{
  sem_wait(&s);
  int v = data;
  data = v + 1;
  sem_post(&s);
  return 0;
}
int main()
{
  pthread_t a, b;
  sem_init(&s, 0, 2);
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  __ESBMC_assert(data == 2, "lost update");
  return 0;
}
