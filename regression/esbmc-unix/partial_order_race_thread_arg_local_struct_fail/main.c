/* #10990: main writes the field of its struct that the thread reads. */
#include <pthread.h>
struct s
{
  int x;
  int y;
};
void *t(void *arg)
{
  int l = ((struct s *)arg)->x;
  return 0;
}
int main()
{
  struct s v = {0, 0};
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  v.x = 1;
  pthread_join(id, 0);
  return 0;
}
