/* A round's value of an array is compared element by element: Bitwuzla
   answered unknown on an equality between whole arrays. */
#include <pthread.h>
#include <assert.h>
char buffer[4];
unsigned next;
void *t1(void *arg)
{
  buffer[next] = 1;
  next = next + 1;
  return 0;
}
void *t2(void *arg)
{
  if (next > 0)
    assert(buffer[next - 1] == 0);
  return 0;
}
int main(void)
{
  pthread_t id1, id2;
  pthread_create(&id1, NULL, t1, NULL);
  pthread_create(&id2, NULL, t2, NULL);
  pthread_join(id1, NULL);
  pthread_join(id2, NULL);
  return 0;
}
