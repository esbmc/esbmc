/* #10990: two fields read in one statement race only with writes to them. */
#include <pthread.h>
struct s
{
  int x;
  int y;
  int z;
} g;
void *t(void *arg)
{
  g.z = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int l = g.x + g.y;
  pthread_join(id, 0);
  return 0;
}
