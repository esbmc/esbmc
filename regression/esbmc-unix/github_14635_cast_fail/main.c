#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>

struct s
{
  int plain;
  _Atomic int field;
};

_Atomic int *inner;

#define OUTER(p) ((struct s *)((char *)(p) - offsetof(struct s, field)))

void *writer(void *arg)
{
  OUTER(inner)->plain = 1;
  return 0;
}

int main(void)
{
  struct s *object = malloc(sizeof(*object));
  if (!object)
    return 0;
  inner = &object->field;
  pthread_t t;
  pthread_create(&t, 0, writer, 0);
  OUTER(inner)->plain = 2;
  pthread_join(t, 0);
  return 0;
}
