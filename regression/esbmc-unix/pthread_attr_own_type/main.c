/* What glibc's headers leave after preprocessing. SIZE is 56, or 36 where a
 * long has 32 bits. */
#include <assert.h>
typedef __SIZE_TYPE__ size_t;
union pthread_attr_t
{
  char __size[SIZE];
  long int __align;
};
typedef union pthread_attr_t pthread_attr_t;
struct sched_param
{
  int __sched_priority;
};
enum
{
  PTHREAD_CREATE_JOINABLE,
  PTHREAD_CREATE_DETACHED
};
int pthread_attr_init(pthread_attr_t *);
int pthread_attr_setdetachstate(pthread_attr_t *, int);
int pthread_attr_getdetachstate(const pthread_attr_t *, int *);
int pthread_attr_setschedpolicy(pthread_attr_t *, int);
int pthread_attr_setschedparam(pthread_attr_t *, const struct sched_param *);
int pthread_attr_getschedparam(const pthread_attr_t *, struct sched_param *);
int pthread_attr_getstacksize(const pthread_attr_t *, size_t *);

int main(void)
{
  struct
  {
    pthread_attr_t attr;
    char next;
  } s = {.next = 9};
  struct sched_param p = {10};
  size_t size;
  int state;

  assert(pthread_attr_init(&s.attr) == 0);
  assert(pthread_attr_setdetachstate(&s.attr, PTHREAD_CREATE_DETACHED) == 0);
  assert(pthread_attr_setschedpolicy(&s.attr, 1) == 0);
  assert(pthread_attr_setschedparam(&s.attr, &p) == 0);
  p.__sched_priority = 0;
  pthread_attr_getschedparam(&s.attr, &p);
  assert(p.__sched_priority == 10);
  pthread_attr_getdetachstate(&s.attr, &state);
  assert(state == PTHREAD_CREATE_DETACHED);
  pthread_attr_getstacksize(&s.attr, &size);
  assert(size != 0);
  assert(s.next == 9);
}
