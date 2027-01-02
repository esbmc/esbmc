#include <pthread.h>
#include <stdlib.h>

struct s
{
  int plain;
  _Atomic int field;
};

_Atomic int *array;
struct s *object;

void *writer(void *arg)
{
  array[1]++;
  object->plain = 1;
  return 0;
}

int main(void)
{
  array = malloc(2 * sizeof(*array));
  object = malloc(sizeof(*object));
  if (!array || !object)
    return 0;
  array[1] = 0;
  object->plain = 0;
  pthread_t t;
  pthread_create(&t, 0, writer, 0);
  int x = array[1] + object->plain;
  pthread_join(t, 0);
  return 0;
}
