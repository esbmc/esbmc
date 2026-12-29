/* #10990: a program preprocessed against glibc's <pthread.h>, whose mutex
 * is a union, frees a recursive mutex once it unlocks it as many times as
 * it locked it, so the update after that may be lost. */
typedef unsigned long int pthread_t;
typedef union
{
  char __size[4];
  int __align;
} pthread_mutexattr_t;
struct __pthread_mutex_s
{
  int __lock;
  unsigned int __count;
  int __owner;
  unsigned int __nusers;
  int __kind;
  short __spins;
  short __elision;
  void *__prev;
  void *__next;
};
typedef union
{
  struct __pthread_mutex_s __data;
  char __size[40];
  long int __align;
} pthread_mutex_t;
enum
{
  PTHREAD_MUTEX_RECURSIVE = 1
};
extern int pthread_create(pthread_t *, const void *, void *(*)(void *), void *);
extern int pthread_join(pthread_t, void **);
extern int pthread_mutexattr_init(pthread_mutexattr_t *);
extern int pthread_mutexattr_settype(pthread_mutexattr_t *, int);
extern int pthread_mutex_init(pthread_mutex_t *, const pthread_mutexattr_t *);
extern int pthread_mutex_lock(pthread_mutex_t *);
extern int pthread_mutex_unlock(pthread_mutex_t *);
extern void __assert_fail(const char *, const char *, unsigned int, const char *);

pthread_mutex_t m;
int x;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_mutex_lock(&m);
  int v = x;
  pthread_mutex_unlock(&m);
  pthread_mutex_unlock(&m);
  x = v + 1;
  return 0;
}
int main()
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  if (x != 2)
    __assert_fail("x == 2", "main.c", 62, "main");
  return 0;
}
